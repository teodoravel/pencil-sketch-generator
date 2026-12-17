"""Small window for the pencil sketch generator: open a photo, make the sketch, save it."""

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from pencil.pipeline import Settings, make_sketch
from pencil.utils import load_image, save_image, to_uint8

FILE_TYPES = [("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("All files", "*.*")]


class SketchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Pencil Sketch Generator")
        self.root.geometry("1180x760")
        self.root.minsize(820, 560)

        self.photo = None    # loaded photo, RGB floats
        self.sketch = None   # last result
        self.path = None
        self.busy = False
        self.events = queue.Queue()  # messages from the worker thread
        self.previews = {}           # keeps the Tk images alive

        self.build_toolbar()
        self.build_sliders()
        self.build_views()
        self.build_status()

        self.root.bind("<Control-o>", lambda e: self.open_image())
        self.root.bind("<Control-s>", lambda e: self.save_sketch())
        self.root.after(100, self.check_events)

    # layout

    def build_toolbar(self):
        bar = ttk.Frame(self.root, padding=(10, 10, 10, 4))
        bar.pack(fill="x")
        ttk.Button(bar, text="Open image", command=self.open_image).pack(side="left")
        self.make_button = ttk.Button(bar, text="Make sketch", command=self.start, state="disabled")
        self.make_button.pack(side="left", padx=6)
        self.save_button = ttk.Button(bar, text="Save sketch", command=self.save_sketch, state="disabled")
        self.save_button.pack(side="left")

        self.color = tk.BooleanVar(value=False)
        self.paper = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Colored pencil", variable=self.color).pack(side="left", padx=(20, 6))
        ttk.Checkbutton(bar, text="Paper texture", variable=self.paper).pack(side="left")

        ttk.Label(bar, text="Size").pack(side="left", padx=(20, 4))
        self.size = tk.StringVar(value="1200")
        ttk.Combobox(bar, textvariable=self.size, values=["800", "1200", "1600", "2000"],
                     width=6, state="readonly").pack(side="left")

    def build_sliders(self):
        box = ttk.Frame(self.root, padding=(10, 0, 10, 4))
        box.pack(fill="x")
        self.lines = self.add_slider(box, "Lines", 0.0, 1.0, 0.8)
        self.line_width = self.add_slider(box, "Line width", 0.5, 2.0, 1.0)
        self.shading = self.add_slider(box, "Shading", 0.0, 2.0, 1.0)
        self.length = self.add_slider(box, "Stroke length", 0.5, 2.0, 1.0)

    def add_slider(self, parent, text, low, high, value):
        frame = ttk.Frame(parent)
        frame.pack(side="left", padx=(0, 18))
        var = tk.DoubleVar(value=value)
        shown = ttk.Label(frame, text=f"{text}: {value:.2f}", width=18)
        shown.pack(anchor="w")
        scale = ttk.Scale(frame, from_=low, to=high, variable=var, length=170,
                          command=lambda v: shown.config(text=f"{text}: {float(v):.2f}"))
        scale.pack()
        return var

    def build_views(self):
        views = ttk.Frame(self.root, padding=(10, 4))
        views.pack(fill="both", expand=True)
        views.columnconfigure(0, weight=1, uniform="v")
        views.columnconfigure(1, weight=1, uniform="v")
        views.rowconfigure(0, weight=1)
        self.left = ttk.Label(views, text="Original", anchor="center", relief="groove")
        self.right = ttk.Label(views, text="Sketch", anchor="center", relief="groove")
        self.left.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.right.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        self.resize_job = None
        views.bind("<Configure>", self.on_resize)

    def build_status(self):
        bar = ttk.Frame(self.root, padding=(10, 4, 10, 10))
        bar.pack(fill="x")
        self.progress = ttk.Progressbar(bar, length=220, maximum=1.0)
        self.progress.pack(side="right")
        self.status = ttk.Label(bar, text="Open an image to start.")
        self.status.pack(side="left")

    # showing images

    def show(self, label, img):
        """Fit an image (float array) into a label, keeping its proportions."""
        if img is None:
            return
        box_w = max(label.winfo_width() - 8, 50)
        box_h = max(label.winfo_height() - 8, 50)
        pil = Image.fromarray(to_uint8(img))
        pil.thumbnail((box_w, box_h), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil)
        self.previews[str(label)] = tk_img
        label.config(image=tk_img, text="")

    def on_resize(self, event):
        # redraw a moment after the window stops changing size
        if self.resize_job:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(150, self.refresh)

    def refresh(self):
        self.show(self.left, self.photo)
        self.show(self.right, self.sketch)

    # actions

    def open_image(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(title="Open image", filetypes=FILE_TYPES)
        if not path:
            return
        try:
            # 2000 px is the biggest size in the menu, no need to keep more
            self.photo = load_image(path, max_side=2000)
        except Exception as error:
            messagebox.showerror("Could not open image", str(error))
            return
        self.path = path
        self.sketch = None
        self.right.config(image="", text="Sketch")
        self.show(self.left, self.photo)
        h, w = self.photo.shape[:2]
        self.status.config(text=f"{os.path.basename(path)}  ({w} x {h})")
        self.make_button.config(state="normal")
        self.save_button.config(state="disabled")
        self.progress["value"] = 0

    def current_settings(self):
        return Settings(max_side=int(self.size.get()), lines=self.lines.get(),
                        line_width=self.line_width.get(), shading=self.shading.get(),
                        stroke_length=self.length.get(), paper=self.paper.get(),
                        color=self.color.get())

    def start(self):
        if self.photo is None or self.busy:
            return
        self.busy = True
        self.make_button.config(state="disabled")
        self.save_button.config(state="disabled")
        settings = self.current_settings()
        threading.Thread(target=self.work, args=(self.photo, settings), daemon=True).start()

    def work(self, photo, settings):
        """Runs in a second thread so the window does not freeze."""
        start = time.time()
        try:
            sketch, _ = make_sketch(photo, settings,
                                    progress=lambda f, text: self.events.put(("progress", f, text)))
            self.events.put(("done", sketch, time.time() - start))
        except Exception as error:
            self.events.put(("error", str(error), 0))

    def check_events(self):
        # Tk widgets can only be changed from the main thread, so the worker
        # sends messages and I read them here
        try:
            while True:
                kind, a, b = self.events.get_nowait()
                if kind == "progress":
                    self.progress["value"] = a
                    self.status.config(text=b + "...")
                elif kind == "done":
                    self.sketch = a
                    self.show(self.right, a)
                    h, w = a.shape[:2]
                    self.status.config(text=f"Done in {b:.1f} s  ({w} x {h})")
                    self.finish()
                else:
                    messagebox.showerror("Something went wrong", a)
                    self.status.config(text="Error")
                    self.finish()
        except queue.Empty:
            pass
        self.root.after(100, self.check_events)

    def finish(self):
        self.busy = False
        self.make_button.config(state="normal")
        if self.sketch is not None:
            self.save_button.config(state="normal")

    def save_sketch(self):
        if self.sketch is None or self.busy:
            return
        name = os.path.splitext(os.path.basename(self.path))[0] + "_sketch.png"
        path = filedialog.asksaveasfilename(title="Save sketch", initialfile=name, defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            save_image(path, self.sketch)
            self.status.config(text=f"Saved {os.path.basename(path)}")


def main():
    try:
        # sharp text on Windows screens with scaling
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    SketchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
