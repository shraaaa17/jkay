"""Particle Portrait.  O = open image, B = background on/off, R = replay, Space = pause"""
import sys, time
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageTk, ImageOps

def make_stamps():
    font = ImageFont.load_default()
    out = []
    for ch in "#%8@&0":
        g = Image.new("L", (8, 12)); ImageDraw.Draw(g).text((1, 0), ch, 255, font)
        out.append(np.array(g.resize((5, 7), Image.LANCZOS), np.float32) / 255)
    return np.stack(out)

STAMPS = make_stamps()
DY, DX = [a.ravel() for a in np.mgrid[0:7, 0:5]]

class Portrait:
    def __init__(self, img, cut):
        w, h = img.size
        s = 800 / max(w, h)
        self.W, self.H = max(2, round(w * s)), max(2, round(h * s))
        rgb = np.array(img.resize((self.W, self.H), Image.LANCZOS))
        mask = np.ones((self.H, self.W), np.uint8)
        if cut:
            H, W = self.H, self.W
            m = np.full((H, W), cv2.GC_PR_BGD, np.uint8)        # maybe background
            m[int(H * .08):, int(W * .15):int(W * .85)] = cv2.GC_PR_FGD
            m[int(H * .8):, int(W * .1):int(W * .9)] = cv2.GC_PR_FGD
            m[:max(2, H // 40)] = cv2.GC_BGD                     # top and upper sides
            m[:H // 2, :W // 20] = m[:H // 2, -(W // 20 + 1):] = cv2.GC_BGD
            m[int(H * .3):int(H * .5), int(W * .35):int(W * .6)] = cv2.GC_FGD
            m[int(H * .9):, int(W * .25):int(W * .75)] = cv2.GC_FGD
            cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), m, None,
                        np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
            found = np.isin(m, (1, 3)).astype(np.uint8)
            if found.mean() > .08:
                mask = found
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        cols, rows = max(1, self.W // 4), max(1, self.H // 5)
        lum = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA) / 255
        m = cv2.resize(mask, (cols, rows), interpolation=cv2.INTER_NEAREST)
        dist = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        dist = cv2.GaussianBlur(dist, (0, 0), 4)
        r, c = np.nonzero(m)
        val = 0.1 + 0.9 * lum[r, c] ** 1.6
        o = np.argsort(val); r, c, val = r[o], c[o], val[o]   # bright dots drawn last
        rng = np.random.default_rng(7)
        n = len(r)
        self.val = val.astype(np.float32)
        self.x = c * 4 - self.W / 2
        self.y = r * 5 - self.H / 2
        self.z = 0.2 * self.W * np.sqrt(dist[r, c] / max(dist.max(), 1))
        self.order = (1 - r / rows) * .9 + rng.random(n) * .1
        self.scatter = rng.normal(0, self.W * .4, (n, 3))
        self.kind = rng.integers(0, len(STAMPS), n)

    def frame(self, t):
        W, H = self.W, self.H
        k = np.clip((t / 6 - self.order * .8) / .2, 0, 1)
        k = k * k * (3 - 2 * k)
        a = np.radians(24) * np.sin((t - 7) * .75) * np.clip((t - 7) / 2, 0, 1)
        away = self.scatter * (1 - k)[:, None]
        px = self.x * np.cos(a) + self.z * np.sin(a) + away[:, 0]
        pz = self.z * np.cos(a) - self.x * np.sin(a) + away[:, 2]
        s = 1200 / np.maximum(1260 - pz, 300)
        sx = (W / 2 + px * s).astype(int)
        sy = (H / 2 + (self.y + away[:, 1]) * s).astype(int)
        i = (k > .01) & (sx >= 0) & (sx < W - 5) & (sy >= 0) & (sy < H - 7)
        img = np.zeros(W * H, np.float32)
        idx = (sy[i, None] + DY) * W + sx[i, None] + DX
        ink = STAMPS[self.kind[i]].reshape(-1, 35) * (self.val[i] * (.35 + .65 * k[i]))[:, None] * 255
        lit = ink > 20
        img[idx[lit]] = ink[lit]
        img = img.reshape(H, W)
        glow = cv2.GaussianBlur(img, (0, 0), 3)
        return Image.fromarray(np.clip(img * 1.45 + glow * .8, 0, 255).astype(np.uint8))

class App:
    def __init__(self, root):
        self.root, self.path, self.p = root, None, None
        self.cut, self.paused, self.t, self.last = True, False, 0.0, time.time()
        root.configure(bg="black")
        bar = tk.Frame(root, bg="black"); bar.pack(side="top", fill="x")
        for text, cmd in (("Open image", self.open), ("Background", self.toggle), ("Replay", self.replay)):
            tk.Button(bar, text=text, command=cmd).pack(side="left", padx=3, pady=3)
        self.view = tk.Label(root, bg="black", bd=0); self.view.pack(fill="both", expand=True)
        root.bind("o", lambda e: self.open()); root.bind("b", lambda e: self.toggle())
        root.bind("r", lambda e: self.replay())
        root.bind("<space>", lambda e: setattr(self, "paused", not self.paused))

    def open(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*.*")])
        if path:
            self.load(path)

    def load(self, path):
        try:
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            p = Portrait(img, self.cut)
        except Exception as e:
            messagebox.showerror("Could not open image", str(e)); return
        self.path, self.p, self.t = path, p, 0.0
        # window takes the picture's shape and keeps it while you resize
        high = min(p.H, self.root.winfo_screenheight() - 160)
        wide = round(high * p.W / p.H)
        self.root.aspect()
        self.root.minsize(240, 240)
        self.root.geometry(f"{wide}x{high + 36}")
        self.root.aspect(wide, high + 36, wide, high + 36)

    def toggle(self):
        self.cut = not self.cut
        if self.path:
            self.load(self.path)

    def replay(self):
        self.t = 0.0

    def tick(self):
        now = time.time()
        if not self.paused:
            self.t += now - self.last
        self.last = now
        if self.p:
            w, h = self.view.winfo_width(), self.view.winfo_height()
            s = min(w / self.p.W, h / self.p.H)
            if s * min(self.p.W, self.p.H) >= 2:
                im = self.p.frame(self.t).resize((int(self.p.W * s), int(self.p.H * s)))
                self.photo = ImageTk.PhotoImage(im)
                self.view.config(image=self.photo)
        self.root.after(15, self.tick)

if __name__ == "__main__":
    root = tk.Tk(); root.title("Particle Portrait"); root.geometry("480x680")
    app = App(root)
    root.after(200, lambda: app.load(sys.argv[1]) if len(sys.argv) > 1 else app.open())
    app.tick(); root.mainloop()
