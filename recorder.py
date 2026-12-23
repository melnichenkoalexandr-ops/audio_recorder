"""Движок записи системного звука (WASAPI loopback) в MP3.

Поток захвата читает звук выбранного output-устройства в режиме
loopback и кладёт блоки в ограниченную очередь. Поток кодирования
достаёт блоки, при необходимости ресемплит/даунмиксит и кодирует
в MP3 через lameenc. GUI опрашивает движок через thread-safe
свойства (state, level, elapsed, error) — прямых вызовов виджетов
из рабочих потоков нет.
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np
import pyaudiowpatch as pyaudio

from mp3_writer import Mp3Writer

# Частоты, которые умеет принимать LAME (MPEG-1/2)
_LAME_RATES = {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000}

_BLOCK_FRAMES = 4096          # ~85 мс при 48 кГц
_QUEUE_MAX_BLOCKS = 64        # ~5.4 с буфера; при переполнении блоки отбрасываются
_LEVEL_DECAY = 0.90           # затухание индикатора уровня между блоками
_POLL_INTERVAL = 0.01         # пауза между опросами буфера, если данных пока нет
_NO_DATA_TIMEOUT = 5.0        # с без данных от устройства -> предупреждение в GUI


def list_loopback_devices() -> list[dict]:
    """Возвращает список WASAPI loopback-устройств (запись со «динамиков»)."""
    with pyaudio.PyAudio() as p:
        return list(p.get_loopback_device_info_generator())


def default_loopback_device(devices: list[dict]) -> dict | None:
    """Loopback-аналог устройств по умолчанию (или первое устройство)."""
    with pyaudio.PyAudio() as p:
        try:
            default = p.get_default_wasapi_loopback()
        except OSError:
            default = None
    if default is not None:
        for dev in devices:
            if dev["index"] == default["index"]:
                return dev
    return devices[0] if devices else None


def choose_output_rate(src_rate: int) -> int:
    """Подбирает частоту для LAME: 8..48 кГц, иначе ближайшая допустимая."""
    src_rate = int(src_rate)
    if src_rate in _LAME_RATES:
        return src_rate
    if src_rate > 48000:
        # 88200/176400 и т.п. лучше приводить к 44100, остальные — к 48000
        return 44100 if src_rate % 44100 == 0 else 48000
    # редкие «нестандартные» частоты ниже 48 кГц
    return 44100 if abs(src_rate - 44100) <= abs(src_rate - 48000) else 48000


class LinearResampler:
    """Линейная передискретизация с сохранением фазы между блоками."""

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        self.ratio = src_rate / dst_rate
        self._pos = 0.0
        self._carry: np.ndarray | None = None

    def process(self, block: np.ndarray) -> np.ndarray:
        """block: (n, channels) float32 -> (m, channels) float32."""
        if self._carry is None:
            self._carry = block[0]
        buf = np.vstack([self._carry[None, :], block])
        n_out = int(np.ceil((len(buf) - 1 - self._pos - 1e-9) / self.ratio))
        if n_out <= 0:
            self._carry = buf[-1]
            return np.empty((0, block.shape[1]), dtype=np.float32)
        positions = self._pos + self.ratio * np.arange(n_out)
        idx = positions.astype(np.intp)
        frac = (positions - idx).astype(np.float32)[:, None]
        out = buf[idx] * (1.0 - frac) + buf[idx + 1] * frac
        self._pos += n_out * self.ratio - (len(buf) - 1)
        self._carry = buf[-1]
        return out.astype(np.float32, copy=False)


def to_stereo_s16(block: np.ndarray) -> bytes:
    """(n, ch) float32 [-1..1] -> baites s16le для LAME (1-2 канала)."""
    if block.shape[1] > 2:
        # Упрощённый даунмикс 5.1/7.1: чётные каналы -> левый, нечётные -> правый
        left = block[:, 0::2].mean(axis=1)
        right = block[:, 1::2].mean(axis=1)
        block = np.stack([left, right], axis=1)
    pcm = np.clip(block * 32767.0, -32768, 32767).astype("<i2")
    return pcm.tobytes()


class ChannelDownmix:
    """Адаптивный даунмик многоканального звука в стерео.

    Оценивает активность каждого канала (пик с затуханием) и усредняет
    только активные каналы. Благодаря этому сигнал в 0/1-м канале
    8-канальных наушников не делится на число пар каналов (иначе
    потеря −12 дБ), а настоящий мультиканальный звук 5.1/7.1
    складывается по каналам, где реально есть сигнал.
    """

    _DECAY = 0.995        # затухание оценки активности между блоками
    _THRESHOLD = 0.01     # ниже этого уровня канал считается тихим

    def __init__(self, channels: int) -> None:
        self.channels = int(channels)
        self._score = np.zeros(max(self.channels, 1), dtype=np.float32)

    def process(self, block: np.ndarray) -> np.ndarray:
        """(n, channels) float32 -> (n, min(channels, 2)) float32."""
        if self.channels <= 2:
            return block                      # стерео/моно — как есть
        if len(block) == 0:
            return np.empty((0, 2), dtype=np.float32)
        peak = np.abs(block).max(axis=0)
        self._score = np.maximum(peak, self._score * self._DECAY)
        active = np.flatnonzero(self._score > self._THRESHOLD)
        even = active[active % 2 == 0]
        odd = active[active % 2 == 1]
        # Фолбэк на пару 0/1, если активных каналов с одной стороны нет
        # (обычно это просто тишина — тогда нечего и складывать).
        left = block[:, even].mean(axis=1) if len(even) else block[:, 0]
        right = block[:, odd].mean(axis=1) if len(odd) else block[:, 1]
        return np.stack([left, right], axis=1).astype(np.float32, copy=False)


class RecordingEngine:
    """Управляет записью: старт, пауза, стоп, состояние для GUI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = "idle"          # idle | recording | paused | stopping | error
        self._error: str | None = None
        self._level = 0.0
        self._level_ts = time.monotonic()
        self._frames_written = 0
        self._dropped = 0
        self._stalled = False         # устройство не отдаёт звук
        self._stalled_name = ""
        self.out_rate = 48000

        self._stop_event = threading.Event()
        self._paused = threading.Event()
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(
            maxsize=_QUEUE_MAX_BLOCKS)
        self._capture_thread: threading.Thread | None = None
        self._encode_thread: threading.Thread | None = None
        self._writer: Mp3Writer | None = None
        self._path = ""
        self._resampler: LinearResampler | None = None
        self._downmix = ChannelDownmix(2)
        self._dropped = 0

    # ---------- thread-safe состояние для GUI ----------

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def level(self) -> float:
        """Пик уровня 0..1; затухает по времени, даже если блоки не приходят."""
        with self._lock:
            level, ts = self._level, self._level_ts
        dt = max(0.0, time.monotonic() - ts)
        # падает в 10 раз за 0.5 с
        return min(max(level * (10.0 ** (-dt / 0.5)), 0.0), 1.0)

    @property
    def dropped(self) -> int:
        """Сколько блоков отброшено из-за переполнения буфера."""
        with self._lock:
            return self._dropped

    @property
    def stalled(self) -> bool:
        """True, если устройство не отдаёт звук (предупреждение, не ошибка).

        Loopback-устройство, через которое сейчас ничего не воспроизводится,
        не присылает данные; запись при этом продолжается.
        """
        with self._lock:
            return self._stalled

    @property
    def stalled_device(self) -> str:
        """Имя устройства, которое не отдаёт звук."""
        with self._lock:
            return self._stalled_name

    @property
    def elapsed(self) -> float:
        """Секунды записанного звука (без пауз)."""
        with self._lock:
            frames = self._frames_written
        return frames / self.out_rate if self.out_rate else 0.0

    @property
    def path(self) -> str:
        return self._path

    # ---------- управление ----------

    def start(self, device: dict, path: str, bitrate: int = 192) -> None:
        with self._lock:
            if self._state not in ("idle", "error"):
                raise RuntimeError("Запись уже идёт")

        # Сначала всё, что может упасть (открытие файла), — состояние пока idle
        src_rate = int(device["defaultSampleRate"])
        channels = int(device["maxInputChannels"])
        out_rate = choose_output_rate(src_rate)
        writer = Mp3Writer(path, out_rate, min(channels, 2), bitrate)

        with self._lock:
            self._state = "recording"
            self._error = None
            self._frames_written = 0
            self._level = 0.0
            self._level_ts = time.monotonic()
            self._dropped = 0
            self._stalled = False
            self._stalled_name = ""
        self._path = path
        self.out_rate = out_rate
        self._resampler = (LinearResampler(src_rate, out_rate)
                           if out_rate != src_rate else None)
        self._downmix = ChannelDownmix(channels)
        self._writer = writer

        self._stop_event.clear()
        self._paused.clear()
        self._queue = queue.Queue(maxsize=_QUEUE_MAX_BLOCKS)
        try:
            self._capture_thread = threading.Thread(
                target=self._capture_loop, args=(device,), name="capture",
                daemon=True)
            self._encode_thread = threading.Thread(
                target=self._encode_loop, name="encode", daemon=True)
            self._capture_thread.start()
            self._encode_thread.start()
        except Exception:
            with self._lock:
                self._state = "idle"
            self._writer = None
            writer.close()
            raise

    def pause(self) -> None:
        if self.state == "recording":
            self._paused.set()
            with self._lock:
                self._state = "paused"

    def resume(self) -> None:
        if self.state == "paused":
            self._paused.clear()
            with self._lock:
                self._state = "recording"

    def stop(self) -> str:
        """Останавливает запись, дописывает MP3. Возвращает путь к файлу."""
        with self._lock:
            if self._state not in ("recording", "paused", "error"):
                return self._path
            self._state = "stopping"
        self._paused.clear()
        self._stop_event.set()
        for thread in (self._capture_thread, self._encode_thread):
            if thread is not None:
                thread.join(timeout=5.0)
        self._capture_thread = self._encode_thread = None
        with self._lock:
            if self._state == "stopping":
                self._state = "idle"
            self._level = 0.0
            self._stalled = False
            self._stalled_name = ""
        return self._path

    # ---------- потоки ----------

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._error = message
            self._stalled = False
            self._stalled_name = ""
            if self._state in ("recording", "paused"):
                self._state = "error"
        self._stop_event.set()
        self._paused.clear()

    def _set_stalled(self, value: bool, name: str = "") -> None:
        """Помечает, отдаёт ли устройство звук (для предупреждения в GUI)."""
        with self._lock:
            self._stalled = bool(value)
            self._stalled_name = name if value else ""

    def _capture_loop(self, device: dict) -> None:
        name = str(device.get("name", ""))
        try:
            with pyaudio.PyAudio() as p:
                stream = p.open(
                    format=pyaudio.paFloat32,
                    channels=int(device["maxInputChannels"]),
                    rate=int(device["defaultSampleRate"]),
                    input=True,
                    input_device_index=int(device["index"]),
                    frames_per_buffer=_BLOCK_FRAMES,
                )
                try:
                    # Неблокирующий опрос: read() на loopback-устройстве,
                    # через которое сейчас ничего не играет, ждёт данные
                    # бесконечно, поэтому сначала спрашиваем буфер.
                    last_alive = time.monotonic()
                    while not self._stop_event.is_set():
                        available = stream.get_read_available()
                        now = time.monotonic()
                        if available > 0:
                            last_alive = now
                            self._set_stalled(False, name)
                        elif now - last_alive > _NO_DATA_TIMEOUT:
                            # Устройство не воспроизводит звук: запись
                            # продолжается, GUI показывает предупреждение.
                            self._set_stalled(True, name)
                        if available < _BLOCK_FRAMES:
                            time.sleep(_POLL_INTERVAL)
                            continue
                        data = stream.read(_BLOCK_FRAMES,
                                           exception_on_overflow=False)
                        if self._paused.is_set():
                            continue  # во время паузы просто отбрасываем звук
                        block = np.frombuffer(data, dtype=np.float32).reshape(
                            -1, int(device["maxInputChannels"]))
                        try:
                            self._queue.put_nowait(block)
                        except queue.Full:
                            with self._lock:
                                self._dropped += 1
                finally:
                    stream.stop_stream()
                    stream.close()
        except Exception as exc:  # устройство отключили и т.п.
            self._set_error(f"Ошибка захвата: {exc}")
        finally:
            self._set_stalled(False, name)
            # сигнализируем кодировщику о завершении (если он ещё ждёт)
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass

    def _encode_loop(self) -> None:
        try:
            while True:
                try:
                    block = self._queue.get(timeout=0.2)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    continue
                if block is None:
                    break
                # Даунмик до ресемпла: обрабатываем 2 канала вместо 8
                block = self._downmix.process(block)
                if self._resampler is not None:
                    block = self._resampler.process(block)
                    if len(block) == 0:
                        continue
                pcm = to_stereo_s16(block)
                self._writer.write(pcm)
                with self._lock:
                    self._frames_written += len(block)
                    peak = float(np.abs(block).max()) if len(block) else 0.0
                    self._level = max(peak, self._level * _LEVEL_DECAY)
                    self._level_ts = time.monotonic()
        except Exception as exc:
            self._set_error(f"Ошибка кодирования: {exc}")
        finally:
            if self._writer is not None:
                try:
                    self._writer.close()
                except Exception as exc:
                    self._set_error(f"Ошибка закрытия файла: {exc}")
                self._writer = None
