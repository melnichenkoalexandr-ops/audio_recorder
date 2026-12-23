#!/usr/bin/env python3
"""«Запись системного звука» — записывает звук Windows (браузер, плееры,
игры и т.п.) в MP3-файл через WASAPI loopback. GUI на Tkinter.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from recorder import (RecordingEngine, default_loopback_device,
                      list_loopback_devices)

BITRATES = ("128 кбит/с", "192 кбит/с", "320 кбит/с")
POLL_MS = 150
DEFAULT_FOLDER = Path(r"D:\Music\Records")


def format_time(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def default_save_path() -> str:
    """Путь нового файла: D:\\Music\\Records (создаётся при необходимости)."""
    folder = DEFAULT_FOLDER
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Диска D: нет (другая машина) — откат на музыку пользователя
        folder = Path.home() / "Music"
        if not folder.is_dir():
            folder = Path.home()
    return str(folder / time.strftime("recording_%Y%m%d_%H%M%S.mp3"))


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.engine = RecordingEngine()
        self.devices: list[dict] = []
        self._error_shown = False

        self._default_device: dict | None = None
        self._non_default = False      # выбрано не устройство по умолчанию

        root.title("Запись системного звука")
        root.geometry("680x270")
        root.minsize(680, 270)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._refresh_devices(keep=False)
        self._apply_ui_state("idle")
        self._poll()

    # ---------- построение интерфейса ----------

    def _build_ui(self) -> None:
        pad = dict(padx=10, pady=5)

        top = ttk.Frame(self.root)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Устройство:").grid(row=0, column=0,
                                                sticky="w", **pad)
        self.device_var = tk.StringVar()
        self.device_box = ttk.Combobox(top, textvariable=self.device_var,
                                       state="readonly")
        self.device_box.grid(row=0, column=1, columnspan=2, sticky="ew", **pad)
        self.btn_refresh = ttk.Button(top, text="Обновить",
                                      command=self._refresh_clicked)
        self.btn_refresh.grid(row=0, column=3, **pad)

        ttk.Label(top, text="Битрейт:").grid(row=1, column=0,
                                             sticky="w", **pad)
        self.bitrate_var = tk.StringVar(value=BITRATES[1])
        self.bitrate_box = ttk.Combobox(top, textvariable=self.bitrate_var,
                                        values=BITRATES, state="readonly",
                                        width=14)
        self.bitrate_box.grid(row=1, column=1, sticky="w", **pad)

        ttk.Label(top, text="Файл:").grid(row=2, column=0,
                                          sticky="w", **pad)
        self.path_var = tk.StringVar(value=default_save_path())
        ttk.Entry(top, textvariable=self.path_var).grid(
            row=2, column=1, sticky="ew", **pad)
        ttk.Button(top, text="Обзор…", command=self._browse).grid(
            row=2, column=2, **pad)

        mid = ttk.Frame(self.root)
        mid.pack(fill="x", padx=10, pady=(8, 2))
        self.timer_label = ttk.Label(mid, text="00:00:00",
                                     font=("Segoe UI", 24))
        self.timer_label.pack(side="left")
        self.level_bar = ttk.Progressbar(mid, maximum=100, length=240,
                                         mode="determinate")
        self.level_bar.pack(side="right", pady=8)

        btns = ttk.Frame(self.root)
        btns.pack(fill="x", padx=10, pady=(4, 6))
        self.btn_start = ttk.Button(btns, text="Запись", command=self._start)
        self.btn_start.pack(side="left", padx=(0, 6))
        self.btn_pause = ttk.Button(btns, text="Пауза",
                                    command=self._toggle_pause)
        self.btn_pause.pack(side="left", padx=6)
        self.btn_stop = ttk.Button(btns, text="Стоп", command=self._stop)
        self.btn_stop.pack(side="left", padx=6)

        self.status = ttk.Label(self.root, text="Готово", anchor="w")
        self.status.pack(fill="x", padx=10, pady=(2, 8))

    # ---------- устройства ----------

    def _refresh_devices(self, keep: bool = True) -> None:
        """Перечисляет loopback-устройства заново, сохраняя выбор.

        Список обновляется и при старте: пока приложение работало,
        индексы устройств могли сдвинуться (подключение/отключение
        наушников), и старый индекс указал бы не на то устройство.
        """
        previous = self._selected_device()
        try:
            devices = list_loopback_devices()
        except Exception as exc:
            if keep and self.devices:
                self.status["text"] = f"Не удалось обновить список: {exc}"
                return
            devices = []
            messagebox.showerror(
                "Ошибка",
                f"Не удалось получить список аудиоустройств:\n{exc}")
        self.devices = devices
        self._default_device = (default_loopback_device(devices)
                                if devices else None)
        default_index = (self._default_device["index"]
                         if self._default_device is not None else None)
        # Имя устройства по умолчанию Windows может быть «Динамики (...)»,
        # даже если играют наушники, — метка помогает не выбрать не тот.
        self.device_box["values"] = [
            d["name"] + (" (по умолчанию)" if d["index"] == default_index
                         else "")
            for d in devices]
        if not devices:
            self.status["text"] = "Аудиоустройства не найдены"
            return
        pos = None
        if keep and previous is not None:
            # Сначала по имени: индексы сдвигаются при изменении списка.
            for i, d in enumerate(devices):
                if d["name"] == previous["name"]:
                    pos = i
                    break
            if pos is None:
                for i, d in enumerate(devices):
                    if d["index"] == previous["index"]:
                        pos = i
                        break
        if pos is None and default_index is not None:
            for i, d in enumerate(devices):
                if d["index"] == default_index:
                    pos = i
                    break
        self.device_box.current(pos if pos is not None else 0)

    def _refresh_clicked(self) -> None:
        self._refresh_devices(keep=True)
        self.status["text"] = "Список устройств обновлён"

    def _selected_device(self) -> dict | None:
        i = self.device_box.current()
        return self.devices[i] if 0 <= i < len(self.devices) else None

    def _is_default(self, device: dict) -> bool:
        return (self._default_device is not None
                and self._default_device["index"] == device["index"])

    def _record_status(self) -> str:
        text = "Идёт запись…"
        if self._non_default:
            text += " · выбрано не устройство по умолчанию"
        return text

    # ---------- команды ----------

    def _browse(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Сохранить запись как",
            defaultextension=".mp3",
            filetypes=[("MP3-файлы", "*.mp3"), ("Все файлы", "*.*")],
            initialfile=Path(self.path_var.get() or default_save_path()).name,
            initialdir=str(Path(self.path_var.get() or default_save_path()).parent),
        )
        if path:
            self.path_var.set(path)

    def _start(self) -> None:
        previous = self._selected_device()
        self._refresh_devices(keep=True)   # список мог устареть за время работы
        device = self._selected_device()
        if device is None:
            messagebox.showwarning("Нет устройства",
                                   "Выберите устройство записи.")
            return
        if previous is not None and previous["name"] != device["name"]:
            messagebox.showwarning(
                "Устройство сменилось",
                f"Устройство «{previous['name']}» больше не найдено.\n"
                f"Выбрано: «{device['name']}».")
        path = self.path_var.get().strip()
        if not path:
            messagebox.showwarning("Нет файла", "Укажите, куда сохранять MP3.")
            return
        if not path.lower().endswith(".mp3"):
            path += ".mp3"
            self.path_var.set(path)
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            bitrate = int(self.bitrate_var.get().split()[0])
            self.engine.start(device, path, bitrate)
        except Exception as exc:
            messagebox.showerror("Ошибка",
                                 f"Не удалось начать запись:\n{exc}")
            return
        self._error_shown = False
        self._non_default = not self._is_default(device)
        self.timer_label["text"] = "00:00:00"
        self._apply_ui_state("recording")
        self.status["text"] = self._record_status()

    def _toggle_pause(self) -> None:
        state = self.engine.state
        if state == "recording":
            self.engine.pause()
            self._apply_ui_state("paused")
        elif state == "paused":
            self.engine.resume()
            self._apply_ui_state("recording")
        self._update_status()

    def _stop(self) -> None:
        path = self.engine.stop()
        self._apply_ui_state("idle")
        if path:
            note = f" (пропущено блоков: {self.engine.dropped})" \
                if self.engine.dropped else ""
            self.status["text"] = f"Сохранено: {path}{note}"

    # ---------- состояние элементов ----------

    def _apply_ui_state(self, state: str) -> None:
        idle = state == "idle"
        for widget in (self.device_box, self.bitrate_box):
            widget.configure(state="readonly" if idle else "disabled")
        self.btn_refresh.configure(state="normal" if idle else "disabled")
        self.btn_start.configure(state="normal" if idle else "disabled")
        self.btn_pause.configure(
            state="normal" if state in ("recording", "paused") else "disabled")
        self.btn_stop.configure(
            state="normal" if state in ("recording", "paused") else "disabled")
        self.btn_pause.configure(
            text="Продолжить" if state == "paused" else "Пауза")

    # ---------- опрос состояния движка ----------

    def _update_status(self) -> None:
        """Показывает состояние записи, включая предупреждения."""
        state = self.engine.state
        if state not in ("recording", "paused"):
            return
        if self.engine.stalled:
            text = (f"⚠ Нет данных от устройства "
                    f"«{self.engine.stalled_device}» — звук идёт "
                    f"в другое устройство?")
        elif state == "paused":
            text = "Пауза"
        else:
            text = self._record_status()
        if self.status["text"] != text:
            self.status["text"] = text

    def _poll(self) -> None:
        state = self.engine.state
        if state == "error" and not self._error_shown:
            self._error_shown = True
            message = self.engine.error or "Неизвестная ошибка"
            self.engine.stop()
            self._apply_ui_state("idle")
            self.status["text"] = f"Ошибка: {message}"
            messagebox.showerror("Ошибка записи", message)
        elif state in ("recording", "paused"):
            self.timer_label["text"] = format_time(self.engine.elapsed)
            self._update_status()
        self.level_bar["value"] = self.engine.level * 100
        self.root.after(POLL_MS, self._poll)

    def _on_close(self) -> None:
        if self.engine.state in ("recording", "paused", "stopping", "error"):
            answer = messagebox.askyesno(
                "Выход",
                "Идёт запись. Остановить и сохранить файл?")
            if not answer:
                return
            self.engine.stop()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    try:
        App(root)
    except Exception:
        messagebox.showerror("Ошибка запуска", traceback.format_exc())
        raise
    root.mainloop()


if __name__ == "__main__":
    main()
