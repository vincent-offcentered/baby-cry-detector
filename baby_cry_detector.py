import os
import time
import json
import queue
import signal
import threading
import subprocess
from dataclasses import dataclass

import numpy as np
import paho.mqtt.client as mqtt


@dataclass
class Config:
    rtsp_url: str

    # MQTT / Home Assistant
    mqtt_host: str = "homeassistant.local"
    mqtt_port: int = 1883
    mqtt_username: str | None = None
    mqtt_password: str | None = None
    mqtt_client_id: str = "baby_cry_detector"
    ha_discovery_prefix: str = "homeassistant"

    # Identity
    device_name: str = "SmartBaby10 Cry Detector"
    device_id: str = "smartbaby10_cry"

    # Audio processing
    sample_rate: int = 16000
    chunk_ms: int = 250          # hop size
    window_ms: int = 1000        # analysis window
    rtsp_transport: str = "tcp"

    # Detection thresholds (tune if needed)
    rms_threshold: float = 0.010       # minimum loudness (normalized)
    cry_band_low: int = 300            # Hz
    cry_band_high: int = 1100          # Hz
    band_ratio_threshold: float = 0.35 # cry-band energy / total energy
    consecutive_windows_to_trigger: int = 6  # 6 * 250ms = 1.5s
    consecutive_windows_to_clear: int = 8    # 8 * 250ms = 2.0s


def load_config() -> Config:
    rtsp_url = os.environ.get("RTSP_URL", "").strip()
    if not rtsp_url:
        raise SystemExit("RTSP_URL is required. Example: rtsp://user:pass@192.168.2.58:8554/Streaming/Channels/101")

    return Config(
        rtsp_url=rtsp_url,
        mqtt_host=os.environ.get("MQTT_HOST", "homeassistant.local"),
        mqtt_port=int(os.environ.get("MQTT_PORT", "1883")),
        mqtt_username=os.environ.get("MQTT_USERNAME") or None,
        mqtt_password=os.environ.get("MQTT_PASSWORD") or None,
        mqtt_client_id=os.environ.get("MQTT_CLIENT_ID", "baby_cry_detector"),
        ha_discovery_prefix=os.environ.get("HA_DISCOVERY_PREFIX", "homeassistant"),
        device_name=os.environ.get("DEVICE_NAME", "SmartBaby10 Cry Detector"),
        device_id=os.environ.get("DEVICE_ID", "smartbaby10_cry"),
    )


class GracefulKiller:
    def __init__(self):
        self.stop = threading.Event()
        signal.signal(signal.SIGINT, self._handler)
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, *_):
        self.stop.set()


def start_ffmpeg_pcm_stream(cfg: Config) -> subprocess.Popen:
    """
    Spawn FFmpeg that reads RTSP and outputs raw signed 16-bit little-endian PCM
    at 16kHz mono to stdout.
    """
    # -vn disables video, -ac 1 mono, -ar 16000 resample
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-rtsp_transport", cfg.rtsp_transport,
        "-i", cfg.rtsp_url,
        "-vn",
        "-ac", "1",
        "-ar", str(cfg.sample_rate),
        "-f", "s16le",
        "pipe:1",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)


def pcm16le_bytes_to_float32(chunk: bytes) -> np.ndarray:
    # int16 -> float32 in [-1, 1]
    audio_i16 = np.frombuffer(chunk, dtype=np.int16)
    return (audio_i16.astype(np.float32)) / 32768.0


def compute_rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x) + 1e-12))


def band_energy_ratio(x: np.ndarray, sr: int, f_low: int, f_high: int) -> float:
    """
    Compute energy ratio in [f_low, f_high] to total energy via rFFT magnitude^2.
    """
    if len(x) == 0:
        return 0.0

    # Apply a Hann window to reduce spectral leakage
    w = np.hanning(len(x)).astype(np.float32)
    xw = x * w

    X = np.fft.rfft(xw)
    mag2 = (X.real * X.real + X.imag * X.imag)

    freqs = np.fft.rfftfreq(len(xw), d=1.0 / sr)

    total = float(np.sum(mag2) + 1e-12)
    band = float(np.sum(mag2[(freqs >= f_low) & (freqs <= f_high)]) + 1e-12)
    return band / total


class HAIntegrator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.enabled = True
        self.client = mqtt.Client(client_id=cfg.mqtt_client_id, clean_session=True)

        if cfg.mqtt_username is not None:
            self.client.username_pw_set(cfg.mqtt_username, cfg.mqtt_password or "")

        self.base = f"{cfg.ha_discovery_prefix}"
        self.avail_topic = f"{cfg.device_id}/availability"
        self.switch_cmd = f"{cfg.device_id}/switch/set"
        self.switch_state = f"{cfg.device_id}/switch/state"
        self.sensor_state = f"{cfg.device_id}/sensor/state"
        self.event_topic = f"{cfg.device_id}/event"
        self.debug_state = f"{cfg.device_id}/debug/state"  # JSON payload for debug metrics

        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def connect(self):
        self.client.connect(self.cfg.mqtt_host, self.cfg.mqtt_port, keepalive=60)
        self.client.loop_start()

    def disconnect(self):
        try:
            self.client.publish(self.avail_topic, "offline", retain=True)
        except Exception:
            pass
        self.client.loop_stop()
        self.client.disconnect()

    def publish_debug(self, rms: float, ratio: float, score: float, decision: str):
        payload = {
            "rms": round(rms, 6),
            "ratio": round(ratio, 6),
            "score": round(score, 6),
            "decision": decision,
        }
        self.client.publish(self.debug_state, json.dumps(payload), retain=False)

    def _on_connect(self, client, userdata, flags, rc):
        # Availability
        client.publish(self.avail_topic, "online", retain=True)

        # Subscribe to switch commands
        client.subscribe(self.switch_cmd)

        # MQTT Discovery: Switch
        sw_unique = f"{self.cfg.device_id}_enabled"
        sw_config_topic = f"{self.base}/switch/{self.cfg.device_id}/enabled/config"
        sw_payload = {
            "name": "Baby Cry Detection",
            "unique_id": sw_unique,
            "command_topic": self.switch_cmd,
            "state_topic": self.switch_state,
            "payload_on": "ON",
            "payload_off": "OFF",
            "availability_topic": self.avail_topic,
            "device": {
                "identifiers": [self.cfg.device_id],
                "name": self.cfg.device_name,
                "manufacturer": "Custom",
                "model": "RTSP Audio Cry Detector",
            },
        }
        client.publish(sw_config_topic, json.dumps(sw_payload), retain=True)

        # MQTT Discovery: Binary Sensor
        bs_unique = f"{self.cfg.device_id}_crying"
        bs_config_topic = f"{self.base}/binary_sensor/{self.cfg.device_id}/crying/config"
        bs_payload = {
            "name": "Baby Crying",
            "unique_id": bs_unique,
            "state_topic": self.sensor_state,
            "payload_on": "ON",
            "payload_off": "OFF",
            "device_class": "sound",
            "availability_topic": self.avail_topic,
            "device": {
                "identifiers": [self.cfg.device_id],
            },
        }
        client.publish(bs_config_topic, json.dumps(bs_payload), retain=True)

# MQTT Discovery: Debug sensors (RMS, ratio, score, decision)
        dbg_topic = self.debug_state

        # 1) RMS
        rms_cfg_topic = f"{self.base}/sensor/{self.cfg.device_id}/rms/config"
        rms_payload = {
            "name": "Cry RMS",
            "unique_id": f"{self.cfg.device_id}_rms",
            "state_topic": dbg_topic,
            "value_template": "{{ value_json.rms }}",
            "unit_of_measurement": "",
            "availability_topic": self.avail_topic,
            "device": {"identifiers": [self.cfg.device_id]},
        }
        client.publish(rms_cfg_topic, json.dumps(rms_payload), retain=True)

        # 2) Band ratio
        ratio_cfg_topic = f"{self.base}/sensor/{self.cfg.device_id}/ratio/config"
        ratio_payload = {
            "name": "Cry Band Ratio",
            "unique_id": f"{self.cfg.device_id}_ratio",
            "state_topic": dbg_topic,
            "value_template": "{{ value_json.ratio }}",
            "unit_of_measurement": "",
            "availability_topic": self.avail_topic,
            "device": {"identifiers": [self.cfg.device_id]},
        }
        client.publish(ratio_cfg_topic, json.dumps(ratio_payload), retain=True)

        # 3) Score
        score_cfg_topic = f"{self.base}/sensor/{self.cfg.device_id}/score/config"
        score_payload = {
            "name": "Cry Score",
            "unique_id": f"{self.cfg.device_id}_score",
            "state_topic": dbg_topic,
            "value_template": "{{ value_json.score }}",
            "unit_of_measurement": "",
            "availability_topic": self.avail_topic,
            "device": {"identifiers": [self.cfg.device_id]},
        }
        client.publish(score_cfg_topic, json.dumps(score_payload), retain=True)

        # 4) Decision text
        decision_cfg_topic = f"{self.base}/sensor/{self.cfg.device_id}/decision/config"
        decision_payload = {
            "name": "Cry Decision",
            "unique_id": f"{self.cfg.device_id}_decision",
            "state_topic": dbg_topic,
            "value_template": "{{ value_json.decision }}",
            "availability_topic": self.avail_topic,
            "device": {"identifiers": [self.cfg.device_id]},
        }
        client.publish(decision_cfg_topic, json.dumps(decision_payload), retain=True)

        # Publish current switch state
        client.publish(self.switch_state, "ON" if self.enabled else "OFF", retain=True)

    def _on_message(self, client, userdata, msg):
        if msg.topic == self.switch_cmd:
            payload = (msg.payload or b"").decode("utf-8", errors="ignore").strip().upper()
            if payload == "ON":
                self.enabled = True
                client.publish(self.switch_state, "ON", retain=True)
            elif payload == "OFF":
                self.enabled = False
                client.publish(self.switch_state, "OFF", retain=True)

    def publish_crying(self, crying: bool):
        self.client.publish(self.sensor_state, "ON" if crying else "OFF", retain=True)

    def publish_event(self, text: str):
        # Non-retained event (for automations if you prefer triggers)
        self.client.publish(self.event_topic, text, retain=False)


def main():
    last_debug_publish = 0.0
    cfg = load_config()
    killer = GracefulKiller()

    ha = HAIntegrator(cfg)
    ha.connect()

    bytes_per_sample = 2  # s16le
    chunk_samples = int(cfg.sample_rate * (cfg.chunk_ms / 1000.0))
    chunk_bytes = chunk_samples * bytes_per_sample

    window_samples = int(cfg.sample_rate * (cfg.window_ms / 1000.0))
    ring = np.zeros(window_samples, dtype=np.float32)
    ring_filled = 0

    crying = False
    on_count = 0
    off_count = 0

    ff = None
    last_reconnect = 0.0

    def connect_ffmpeg():
        nonlocal ff
        if ff is not None:
            try:
                ff.kill()
            except Exception:
                pass
        ff = start_ffmpeg_pcm_stream(cfg)

    connect_ffmpeg()

    # Small helper to read exactly N bytes (or return b'' on EOF)
    def read_exact(n: int) -> bytes:
        nonlocal ff
        if ff is None or ff.stdout is None:
            return b""
        data = b""
        while len(data) < n and not killer.stop.is_set():
            chunk = ff.stdout.read(n - len(data))
            if not chunk:
                return b""
            data += chunk
        return data

    # Initialize HA sensor state
    ha.publish_crying(False)

    print("Cry detector started. MQTT discovery should create a switch + sensor in Home Assistant.")
    print("Stopping: Ctrl+C")

    while not killer.stop.is_set():
        # If disabled, keep the stream alive but do no detection
        if not ha.enabled:
            time.sleep(0.25)
            continue

        raw = read_exact(chunk_bytes)
        if not raw:
            # ffmpeg died or stream broke: reconnect with backoff
            now = time.time()
            if now - last_reconnect > 2.0:
                last_reconnect = now
                ha.publish_event("stream_reconnect")
                connect_ffmpeg()
            time.sleep(0.5)
            continue

        x = pcm16le_bytes_to_float32(raw)

        # Update ring buffer
        n = len(x)
        if n >= window_samples:
            ring[:] = x[-window_samples:]
            ring_filled = window_samples
        else:
            ring = np.roll(ring, -n)
            ring[-n:] = x
            ring_filled = min(window_samples, ring_filled + n)

        # Wait until window is filled
        if ring_filled < window_samples:
            continue

        # Detection features
        rms = compute_rms(ring)
        ratio = band_energy_ratio(ring, cfg.sample_rate, cfg.cry_band_low, cfg.cry_band_high)

        # Combine into a 0..1 score for debugging/tuning
        # Score rises when rms exceeds threshold and ratio exceeds threshold.
        rms_score = min(1.0, max(0.0, (rms - cfg.rms_threshold) / (cfg.rms_threshold + 1e-9)))
        ratio_score = min(1.0, max(0.0, (ratio - cfg.band_ratio_threshold) / (cfg.band_ratio_threshold + 1e-9)))
        score = 0.5 * rms_score + 0.5 * ratio_score

        is_cry_like = (rms >= cfg.rms_threshold) and (ratio >= cfg.band_ratio_threshold)


        if is_cry_like:
            on_count += 1
            off_count = 0
        else:
            off_count += 1
            on_count = 0

        now = time.time()
        if now - last_debug_publish >= 1.0:
            last_debug_publish = now
            decision = "cry_like" if is_cry_like else "quiet"
            ha.publish_debug(rms=rms, ratio=ratio, score=score, decision=decision)


        # Hysteresis / persistence
        if not crying and on_count >= cfg.consecutive_windows_to_trigger:
            crying = True
            ha.publish_crying(True)
            ha.publish_event("cry_start")
        elif crying and off_count >= cfg.consecutive_windows_to_clear:
            crying = False
            ha.publish_crying(False)
            ha.publish_event("cry_end")

    # Cleanup
    try:
        if ff is not None:
            ff.kill()
    except Exception:
        pass

    ha.disconnect()
    print("Stopped.")


if __name__ == "__main__":
    main()


