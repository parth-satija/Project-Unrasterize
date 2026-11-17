import os
import glob
import tkinter as tk
from PIL import Image, ImageTk

class NormalMontageViewer:
    def __init__(self, root, renders_dir):
        self.root = root
        self.root.title("Normal Montage Viewer")
        
        # Find all asset folders
        self.assets = sorted([os.path.basename(p) for p in glob.glob(os.path.join(renders_dir, "asset*")) if os.path.isdir(p)])
        if not self.assets:
            self.assets = sorted([d for d in os.listdir(renders_dir) if os.path.isdir(os.path.join(renders_dir, d))])
        
        self.renders_dir = renders_dir
        self.asset_idx = 0
        self.view_idx = 0
        self.normal_files = []
        
        # UI Elements
        self.label_info = tk.Label(root, text="", font=("Arial", 14))
        self.label_info.pack(pady=5)
        
        self.canvas_label = tk.Label(root)
        self.canvas_label.pack(fill=tk.BOTH, expand=True)
        
        # Bind keys:
        # - Right arrow: next image (view)
        # - Left arrow: prev image (view)
        # - Shift key: switch to next asset
        # - Control key: switch to previous asset
        self.root.bind("<Right>", self.next_image)
        self.root.bind("<Left>", self.prev_image)
        self.root.bind("<Shift_L>", self.next_asset)
        self.root.bind("<Shift_R>", self.next_asset)
        self.root.bind("<Control_L>", self.prev_asset)
        self.root.bind("<Control_R>", self.prev_asset)
        
        # Load first asset
        self.load_asset()

    def load_asset(self):
        if not self.assets:
            return
        asset_name = self.assets[self.asset_idx]
        asset_path = os.path.join(self.renders_dir, asset_name)
        self.normal_files = sorted(glob.glob(os.path.join(asset_path, "*_normal.png")))
        if not self.normal_files:
            self.normal_files = sorted(glob.glob(os.path.join(asset_path, "*.png")))
        self.view_idx = 0
        self.show_image()

    def show_image(self):
        if not self.normal_files:
            self.label_info.config(text=f"Asset: {self.assets[self.asset_idx]} (No normal images found)")
            self.canvas_label.config(image='')
            return
        
        img_path = self.normal_files[self.view_idx]
        try:
            pil_img = Image.open(img_path)
            self.current_img = ImageTk.PhotoImage(pil_img)
            self.canvas_label.config(image=self.current_img)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            
        info_text = f"Asset [{self.asset_idx+1}/{len(self.assets)}]: {self.assets[self.asset_idx]}  |  View [{self.view_idx+1}/{len(self.normal_files)}]: {os.path.basename(img_path)}"
        self.label_info.config(text=info_text)

    def next_image(self, event=None):
        if self.normal_files:
            self.view_idx = (self.view_idx + 1) % len(self.normal_files)
            self.show_image()

    def prev_image(self, event=None):
        if self.normal_files:
            self.view_idx = (self.view_idx - 1) % len(self.normal_files)
            self.show_image()

    def next_asset(self, event=None):
        if self.assets:
            self.asset_idx = (self.asset_idx + 1) % len(self.assets)
            self.load_asset()

    def prev_asset(self, event=None):
        if self.assets:
            self.asset_idx = (self.asset_idx - 1) % len(self.assets)
            self.load_asset()

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("800x800")
    renders_path = r"D:\project\renders"
    app = NormalMontageViewer(root, renders_path)
    root.mainloop()
