#!/usr/bin/env python3
"""Самопроверка записи системного звука (без GUI).

Что делает:
  1. Проигрывает синус 440 Гц через устройство по умолчанию.
  2. Параллельно записывает loopback в MP3 (движок из recorder.py).
  3. Проверяет паузу: во время паузы звук в файл не попадает.
  4. Проверяет MP3: заголовок, длительность, уровень сигнала.
  5. Проверяет даунмик: сигнал в 0/1-м канале 7.1 не теряет громкость.
  6. Проверяет предупреждение «нет данных» на неактивном устройстве
     (раньше такое устройство просто вешало запись).

Запуск:  python test_record.py
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pyaudiowpatch as pyaudio

from recorder import (ChannelDownmix, RecordingEngine, _NO_DATA_TIMEOUT,
                      choose_output_rate, default_loopback_device,
                      list_loopback_devices, LinearResampler, to_stereo_s16)

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    mark = "OK " if condition else "FAIL"
    print(f"  [{mark}] {message}")
    if not condition:
        FAILURES.append(message)


def play_sine(duration: float, stop_event: threading.Event) -> None:
    """Проигрывает синус 440 Гц на устройстве по умолчанию."""
    freq, amp = 440.0, 0.3
    with pyaudio.PyAudio() as p:
        out = p.get_default_wasapi_device(d_out=True)
        rate = int(out["defaultSampleRate"])
        stream = p.open(format=pyaudio.paFloat32, channels=2, rate=rate,
                        output=True, output_device_index=int(out["index"]),
                        frames_per_buffer=4096)
        try:
            written = 0
            total = int(duration * rate)
            while written < total and not stop_event.is_set():
                n = min(4096, total - written)
                t = np.arange(written, written + n)
                wave = (amp * np.sin(2 * np.pi * freq * t / rate)
                        ).astype(np.float32)
                data = np.stack([wave, wave], axis=1).tobytes()
                stream.write(data)
                written += n
        finally:
            stream.stop_stream()
            stream.close()


def mp3_size_estimate_ms(path: Path, bitrate_kbps: int) -> float:
    """Оценка длительности CBR-MP3 по размеру файла."""
    return path.stat().st_size * 8 / (bitrate_kbps * 1000) * 1000


def is_mp3(path: Path) -> bool:
    head = path.read_bytes()[:3]
    if head[:3] == b"ID3":
        return True
    with open(path, "rb") as f:
        b0, b1 = f.read(2)
    return b0 == 0xFF and (b1 & 0xE0) == 0xE0


def test_helpers() -> None:
    print("Вспомогательные функции:")
    check(choose_output_rate(48000) == 48000, "частота 48000 не меняется")
    check(choose_output_rate(44100) == 44100, "частота 44100 не меняется")
    check(choose_output_rate(96000) == 48000, "96000 -> 48000")
    check(choose_output_rate(88200) == 44100, "88200 -> 44100")

    # Ресемплер: синус 44100 -> 48000, длина и амплитуда сохраняются
    src = 44100
    t = np.arange(src)  # 1 секунда
    sine = (0.5 * np.sin(2 * np.pi * 440 * t / src)).astype(np.float32)
    sine = sine.reshape(-1, 1)
    res = LinearResampler(src, 48000)
    out = np.vstack([res.process(sine[i:i + 1024])
                     for i in range(0, len(sine), 1024)])
    check(abs(len(out) - 48000) <= 2, f"ресемпл 44100->48000: {len(out)} сэмплов")
    check(abs(float(np.abs(out).max()) - 0.5) < 0.02,
          "амплитуда после ресемпла ~0.5")

    # Даунмикс: 4 канала не падают в ошибку, формат s16le
    block = np.full((100, 4), 0.5, dtype=np.float32)
    raw = to_stereo_s16(block)
    check(len(raw) == 100 * 2 * 2, "4 канала -> стерео s16le")


def test_downmix() -> None:
    print("Даунмик многоканального устройства (8 каналов, как у наушников):")
    dm = ChannelDownmix(8)
    block = np.zeros((4096, 8), dtype=np.float32)
    block[:, 0] = 0.3
    block[:, 1] = 0.3
    out = dm.process(block)
    check(out.shape == (4096, 2), "8 каналов -> стерео")
    check(abs(float(np.abs(out).max()) - 0.3) < 1e-6,
          "сигнал в 0/1 сохраняет громкость (раньше делился на 4 = -12 дБ)")
    check(np.allclose(out[:, 0], 0.3) and np.allclose(out[:, 1], 0.3),
          "L берётся из чётных каналов, R — из нечётных")
    raw = to_stereo_s16(out)
    check(len(raw) == 4096 * 2 * 2, "даунмик -> s16le (2 байта x 2 канала)")

    # Тихий блок после активного: форма не ломается, маска не мигает
    silent = np.zeros((4096, 8), dtype=np.float32)
    out2 = dm.process(silent)
    check(out2.shape == (4096, 2) and float(np.abs(out2).max()) == 0.0,
          "тихий блок после активного -> тишина нужной формы")

    # Настоящий 5.1: сигнал во всех каналах -> честное усреднение
    dm51 = ChannelDownmix(6)
    full = np.full((100, 6), 0.4, dtype=np.float32)
    out3 = dm51.process(full)
    check(out3.shape == (100, 2) and np.allclose(out3, 0.4),
          "5.1 со сигналом во всех каналах -> 0.4 без искажений")

    # Стерео и моно не меняются
    stereo = np.full((10, 2), 0.5, dtype=np.float32)
    check(np.array_equal(ChannelDownmix(2).process(stereo), stereo),
          "стерео проходит без изменений")
    mono = np.full((10, 1), 0.25, dtype=np.float32)
    check(np.array_equal(ChannelDownmix(1).process(mono), mono),
          "моно проходит без изменений")


def test_recording() -> None:
    print("Запись loopback под синус:")
    devices = list_loopback_devices()
    check(bool(devices), f"loopback-устройства найдены: {len(devices)}")
    device = default_loopback_device(devices)
    check(device is not None, f"устройство по умолчанию: "
          f"{device['name'] if device else 'нет'}")

    tmp = Path(tempfile.gettempdir()) / "sysrec_test.mp3"
    if tmp.exists():
        tmp.unlink()

    engine = RecordingEngine()
    stop_play = threading.Event()
    player = threading.Thread(target=play_sine, args=(12.0, stop_play),
                              daemon=True)
    player.start()
    time.sleep(0.5)  # дать проигрывателю стартнуть

    engine.start(device, str(tmp), bitrate=192)
    time.sleep(3.0)
    level_during = engine.level
    engine.pause()
    time.sleep(2.0)                     # пауза: сюда ничего не пишется
    engine.resume()
    time.sleep(3.0)
    path = Path(engine.stop())
    stop_play.set()
    player.join(timeout=5)

    check(path.exists() and path.stat().st_size > 0,
          f"файл создан: {path} ({path.stat().st_size if path.exists() else 0} байт)")
    check(is_mp3(path), "файл начинается с валидного MP3-заголовка")
    check(level_during > 0.15,
          f"уровень сигнала во время записи: {level_during:.3f} "
          f"(сигнал 0.3 не должен делиться даунмиком)")

    elapsed = engine.elapsed
    estimate = mp3_size_estimate_ms(path, 192) / 1000
    check(abs(elapsed - 6.0) <= 1.0,
          f"записано ~6 с (фактически {elapsed:.2f} с, пауза исключена)")
    check(abs(estimate - elapsed) <= 1.5,
          f"размер файла соответствует длительности "
          f"(~{estimate:.1f} с по CBR 192)")
    check(engine.dropped == 0, f"нет пропущенных блоков ({engine.dropped})")

    path.unlink(missing_ok=True)


def probe_idle(device: dict, timeout: float = 0.6) -> bool:
    """True, если loopback-устройство не отдаёт звук за timeout секунд."""
    with pyaudio.PyAudio() as p:
        try:
            stream = p.open(format=pyaudio.paFloat32,
                            channels=int(device["maxInputChannels"]),
                            rate=int(device["defaultSampleRate"]),
                            input=True,
                            input_device_index=int(device["index"]),
                            frames_per_buffer=4096)
        except Exception:
            return False
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout:
                if stream.get_read_available() > 0:
                    return False
                time.sleep(0.02)
            return True
        finally:
            stream.stop_stream()
            stream.close()


def test_stalled() -> None:
    print("Предупреждение «нет данных от устройства»:")
    devices = list_loopback_devices()
    idle = next((d for d in devices if probe_idle(d)), None)
    if idle is None:
        print("  [SKIP] все loopback-устройства сейчас активны")
        return
    print(f"  неактивное устройство: {idle['name']}")

    tmp = Path(tempfile.gettempdir()) / "sysrec_stalled.mp3"
    tmp.unlink(missing_ok=True)
    engine = RecordingEngine()
    engine.start(idle, str(tmp), bitrate=128)
    check(engine.state == "recording",
          "запись стартовала на неактивном устройстве")

    t0 = time.monotonic()
    while time.monotonic() - t0 < 8.0 and not engine.stalled:
        time.sleep(0.1)
    waited = time.monotonic() - t0
    check(engine.stalled, f"предупреждение поднялось за {waited:.1f} с "
                          f"(лимит {_NO_DATA_TIMEOUT} с)")
    check(engine.state == "recording",
          "запись продолжается, а не зависла и не упала")

    t0 = time.monotonic()
    path = Path(engine.stop())
    check(time.monotonic() - t0 < 2.0, "стоп отрабатывает быстро")
    check(path.exists(), "файл закрыт и сохранён")
    path.unlink(missing_ok=True)


def main() -> int:
    test_helpers()
    test_downmix()
    test_recording()
    test_stalled()
    print()
    if FAILURES:
        print(f"ПРОВАЛЕНО проверок: {len(FAILURES)}")
        for item in FAILURES:
            print(f"  - {item}")
        return 1
    print("Все проверки пройдены.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
