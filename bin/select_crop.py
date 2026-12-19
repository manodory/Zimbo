#!/usr/bin/env python3
"""
Interactive GUI to pick the subtitle crop region (x, y, w, h) for extract_subs.py.

Scrub the time slider to land on a frame that actually shows a subtitle (not
every frame does), drag a rectangle over the subtitle area with the mouse,
then click "Use this crop" (or press Enter) to confirm. The resulting box is
printed as 'x,y,w,h', ready to pass straight to extract_subs.py's --crop
option.

Usage:
    python select_crop.py <video> [--time SEC] [--out crop.txt]
"""
import argparse
import os
import statistics
import subprocess
import sys
import tempfile
import tkinter as tk

from PIL import Image, ImageDraw, ImageTk


def grab_frame(video, t, out_path):
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(t),
        "-i", video,
        "-frames:v", "1",
        out_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def probe_duration(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", video],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return float(out)


def apply_dark_mode(root):
    colors = {
        "*background": "#25282d",
        "*foreground": "#d7dbe0",
        "*selectBackground": "#496b8c",
        "*selectForeground": "#f2f4f7",
        "*activeBackground": "#424851",
        "*activeForeground": "#f2f4f7",
        "*troughColor": "#202328",
        "*highlightColor": "#454b54",
        "*highlightBackground": "#25282d",
        "*highlightThickness": "1",
        "*insertBackground": "#d7dbe0",
    }
    for option, value in colors.items():
        root.option_add(option, value)
    root.configure(background=colors["*background"])


class CropSelector:
    def __init__(self, root, video, duration, initial_time, tmp_dir):
        self.root = root
        self.video = video
        self.duration = duration
        self.tmp_dir = tmp_dir
        self.frame_path = os.path.join(tmp_dir, "preview.png")

        self.orig_w = self.orig_h = None
        self.scale = 1.0
        self.tk_img = None

        self.rect = None
        self.start_x = self.start_y = None
        self.box = None  # (x, y, w, h) in original-frame pixel coords
        self.sample_mode = False
        self.sample_points = []
        self.sample_line = None
        self.sample_lines = []
        self.sample_mask = None
        self.subtitle_color = None

        self.canvas = tk.Canvas(root, cursor="cross")
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        tk.Label(
            root,
            text="Scrub the slider until a subtitle is visible (not every frame has one), "
                 "then drag a rectangle over it. Click 'Use this crop' (or Enter) to confirm. "
                 "Optionally sample the subtitle fill color by brushing along a letter's solid fill. "
                 "Esc to cancel.",
            wraplength=900, justify="left",
        ).pack(pady=4, fill="x")

        sample_frame = tk.Frame(root)
        sample_frame.pack(pady=2)
        self.sample_var = tk.BooleanVar(value=False)
        self.sample_button = tk.Checkbutton(
            sample_frame,
            text="Sample subtitle fill color (optional)",
            variable=self.sample_var,
            command=self.toggle_sample_mode,
            state="disabled",
        )
        self.sample_button.pack(side="left", padx=4)
        tk.Button(
            sample_frame, text="Clear color sample", command=self.clear_color_sample
        ).pack(side="left", padx=4)
        self.sample_swatch = tk.Label(
            sample_frame, text=" ", width=3, height=1, relief="solid", borderwidth=1
        )
        self.sample_status = tk.Label(sample_frame, text="Select a crop before sampling.")
        self.sample_status.pack(side="left", padx=4)

        slider_frame = tk.Frame(root)
        slider_frame.pack(fill="x", padx=8)
        self.time_var = tk.DoubleVar(value=initial_time)
        self.slider = tk.Scale(
            slider_frame, from_=0, to=max(duration, 0.1), orient="horizontal",
            resolution=0.1, variable=self.time_var, showvalue=False,
            command=self.on_slider_move,
        )
        self.slider.pack(side="left", fill="x", expand=True)
        self.time_label = tk.Label(slider_frame, text="", width=10)
        self.time_label.pack(side="left", padx=6)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=4)
        self.confirm_btn = tk.Button(
            btn_frame, text="Use this crop", command=self.confirm, state="disabled"
        )
        self.confirm_btn.pack(side="left", padx=4)
        tk.Button(btn_frame, text="Cancel", command=self.cancel).pack(side="left", padx=4)

        root.bind("<Return>", lambda e: self.confirm())
        root.bind("<Escape>", lambda e: self.cancel())
        root.protocol("WM_DELETE_WINDOW", self.cancel)

        self.load_frame(initial_time)

    def _update_time_label(self, t):
        self.time_label.config(text=f"{t:6.1f}s")

    def on_slider_move(self, value):
        self._update_time_label(float(value))

    def on_slider_release(self, event):
        self.load_frame(self.time_var.get())

    def load_frame(self, t):
        t = max(0.0, min(t, self.duration))
        self._update_time_label(t)
        try:
            grab_frame(self.video, t, self.frame_path)
        except subprocess.CalledProcessError as e:
            print(f"Warning: failed to grab frame at t={t:.1f}s: {e}", file=sys.stderr)
            return

        img = Image.open(self.frame_path)
        self.frame_img = img.convert("RGB")
        self.orig_w, self.orig_h = img.size
        self.sample_mask = Image.new("L", (self.orig_w, self.orig_h), 0)
        self.sample_points = []
        self.sample_line = None
        self.sample_lines = []
        self.subtitle_color = None
        self.sample_var.set(False)
        self.sample_mode = False
        self._hide_sample_swatch()
        self.sample_button.config(state="normal" if self.box else "disabled")
        self.sample_status.config(
            text="Select a crop before sampling." if not self.box else "No color sampled."
        )

        screen_w = self.root.winfo_screenwidth() - 100
        screen_h = self.root.winfo_screenheight() - 260
        self.scale = min(1.0, screen_w / self.orig_w, screen_h / self.orig_h)
        disp_w = int(self.orig_w * self.scale)
        disp_h = int(self.orig_h * self.scale)

        display_img = img.resize((disp_w, disp_h), Image.LANCZOS) if self.scale != 1.0 else img
        self.tk_img = ImageTk.PhotoImage(display_img)
        self.canvas.config(width=disp_w, height=disp_h)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        self.rect = None

        # Re-draw the existing selection (scaled) on the new frame, if any.
        if self.box:
            x, y, w, h = self.box
            x0, y0 = x * self.scale, y * self.scale
            x1, y1 = (x + w) * self.scale, (y + h) * self.scale
            self.rect = self.canvas.create_rectangle(x0, y0, x1, y1, outline="red", width=2)

    def on_press(self, event):
        if self.sample_mode:
            point = self._sample_point(event)
            if point is None:
                self.sample_points = []
                self.sample_status.config(text="Brush inside the selected crop.")
                return
            self.sample_points = [point]
            self.sample_line = self.canvas.create_line(
                event.x, event.y, event.x, event.y,
                fill="#00ffff", width=7, capstyle=tk.ROUND, smooth=True,
            )
            self.sample_lines.append(self.sample_line)
            return

        self.start_x, self.start_y = event.x, event.y
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(
            self.start_x, self.start_y, self.start_x, self.start_y, outline="red", width=2
        )

    def on_drag(self, event):
        if self.sample_mode:
            if not self.sample_points:
                return
            point = self._sample_point(event)
            if point is None:
                return
            self.sample_points.append(point)
            self.canvas.coords(
                self.sample_line,
                *[coord for p in self.sample_points for coord in (p[0] * self.scale, p[1] * self.scale)],
            )
            return
        self.canvas.coords(self.rect, self.start_x, self.start_y, event.x, event.y)

    def on_release(self, event):
        if self.sample_mode:
            if self.sample_points:
                self._draw_sample_stroke(self.sample_points)
                self.sample_points = []
                self._update_sampled_color()
            return

        x0, y0 = self.start_x, self.start_y
        x1, y1 = event.x, event.y
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        disp_w = int(self.orig_w * self.scale)
        disp_h = int(self.orig_h * self.scale)
        x0 = max(0, min(x0, disp_w))
        x1 = max(0, min(x1, disp_w))
        y0 = max(0, min(y0, disp_h))
        y1 = max(0, min(y1, disp_h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            self.confirm_btn.config(state="disabled")
            self.box = None
            self.clear_color_sample()
            self.sample_button.config(state="disabled")
            return
        ox0, oy0 = x0 / self.scale, y0 / self.scale
        ox1, oy1 = x1 / self.scale, y1 / self.scale
        x, y = int(round(ox0)), int(round(oy0))
        w, h = int(round(ox1 - ox0)), int(round(oy1 - oy0))
        w = max(2, min(w, self.orig_w - x))
        h = max(2, min(h, self.orig_h - y))
        self.box = (x, y, w, h)
        self.clear_color_sample()
        self.sample_button.config(state="normal")
        self.confirm_btn.config(state="normal")

    def _sample_point(self, event):
        if not self.box:
            return None
        x = max(0, min(int(round(event.x / self.scale)), self.orig_w - 1))
        y = max(0, min(int(round(event.y / self.scale)), self.orig_h - 1))
        box_x, box_y, box_w, box_h = self.box
        if not (box_x <= x < box_x + box_w and box_y <= y < box_y + box_h):
            return None
        return x, y

    def _draw_sample_stroke(self, points):
        brush_width = max(1, int(round(3 / self.scale)))
        draw = ImageDraw.Draw(self.sample_mask)
        draw.line(points, fill=255, width=brush_width)
        radius = brush_width // 2
        for x, y in (points[0], points[-1]):
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=255,
            )

    def _update_sampled_color(self):
        bounds = self.sample_mask.getbbox()
        if not bounds:
            return
        left, top, right, bottom = bounds
        mask = self.sample_mask.crop(bounds).load()
        pixels = self.frame_img.crop(bounds).load()
        channels = [[], [], []]
        for y in range(bottom - top):
            for x in range(right - left):
                if mask[x, y]:
                    pixel = pixels[x, y]
                    for channel in range(3):
                        channels[channel].append(pixel[channel])
        if not channels[0]:
            return
        self.subtitle_color = tuple(
            int(round(statistics.median(channel))) for channel in channels
        )
        self.sample_status.config(
            text="#{:02X}{:02X}{:02X}".format(*self.subtitle_color)
        )
        self._show_sample_swatch()

    def toggle_sample_mode(self):
        self.sample_mode = self.sample_var.get()
        self.sample_points = []
        if self.sample_mode:
            self._hide_sample_swatch()
            self.sample_status.config(text="Brush along a letter's solid fill, avoiding its outline.")
        elif self.subtitle_color:
            self.sample_status.config(
                text="#{:02X}{:02X}{:02X}".format(*self.subtitle_color)
            )
            self._show_sample_swatch()
        else:
            self._hide_sample_swatch()
            self.sample_status.config(text="No color sampled.")

    def _show_sample_swatch(self):
        color = "#{:02X}{:02X}{:02X}".format(*self.subtitle_color)
        self.sample_swatch.config(background=color)
        self.sample_swatch.pack(side="left", padx=4, before=self.sample_status)

    def _hide_sample_swatch(self):
        self.sample_swatch.pack_forget()

    def clear_color_sample(self):
        if self.sample_mask is not None:
            self.sample_mask = Image.new("L", (self.orig_w, self.orig_h), 0)
        self.subtitle_color = None
        self.sample_points = []
        for line in getattr(self, "sample_lines", []):
            self.canvas.delete(line)
        self.sample_lines = []
        self.sample_line = None
        if hasattr(self, "sample_status"):
            self._hide_sample_swatch()
            self.sample_status.config(
                text="No color sampled." if self.box else "Select a crop before sampling."
            )

    def confirm(self):
        if self.box:
            self.root.quit()

    def cancel(self):
        self.box = None
        self.root.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument(
        "--time", type=float, default=None,
        help="Initial slider timestamp (seconds). Defaults to 10%% into the video.",
    )
    ap.add_argument(
        "--out", default=None,
        help="Optional file to write the resulting 'x,y,w,h' crop box to.",
    )
    ap.add_argument(
        "--dark-mode", action="store_true",
        help="Use dark colors for the crop selector window.",
    )
    args = ap.parse_args()

    try:
        duration = probe_duration(args.video)
    except Exception as e:
        print(f"Could not determine video duration via ffprobe: {e}", file=sys.stderr)
        sys.exit(1)

    initial_time = args.time if args.time is not None else max(0.0, duration * 0.1)

    with tempfile.TemporaryDirectory() as tmp:
        root = tk.Tk()
        root.title("Select subtitle crop region")
        if args.dark_mode:
            apply_dark_mode(root)
        selector = CropSelector(root, args.video, duration, initial_time, tmp)
        # Grab on slider release (not on every drag tick) to avoid spawning
        # ffmpeg dozens of times per second while scrubbing.
        selector.slider.bind("<ButtonRelease-1>", selector.on_slider_release)
        root.mainloop()
        root.destroy()

    if not selector.box:
        print("Cancelled - no crop selected.")
        sys.exit(1)

    x, y, w, h = selector.box
    crop_str = f"{x},{y},{w},{h}"
    print(f"Selected crop (x,y,w,h): {crop_str}")
    if selector.subtitle_color:
        color_str = ",".join(str(channel) for channel in selector.subtitle_color)
        print(f"Sampled subtitle fill color (RGB): {color_str}")
        crop_data = f"{crop_str}\ncolor={color_str}\n"
    else:
        crop_data = crop_str + "\n"
    print(f"Pass it to extract_subs.py with:  --crop {crop_str}")

    if args.out:
        with open(args.out, "w") as f:
            f.write(crop_data)
        print(f"Wrote crop box to {args.out}")


if __name__ == "__main__":
    main()
