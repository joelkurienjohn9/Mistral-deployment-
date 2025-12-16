import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import subprocess
import sys
import threading
import os

# Install PyTorch with CUDA support if not available
def install_torch_cuda():
    try:
        import torch
        print(f"PyTorch {torch.__version__} already installed")
        if torch.cuda.is_available():
            print(f"CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("Warning: PyTorch installed but CUDA not available")
    except ImportError:
        print("Installing PyTorch with CUDA support...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "torch", "torchvision", 
            "--index-url", "https://download.pytorch.org/whl/cu124"
        ])
        print("PyTorch with CUDA installed successfully")

# Install torch before importing
install_torch_cuda()

import torch
from transformers import AutoProcessor, AutoModelForCausalLM

class Florence2GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Florence-2 Model Testing GUI")
        self.root.geometry("1400x900")

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        self.model = None
        self.processor = None
        self.current_image = None
        self.current_image_pil = None
        self.result_image = None

        self.setup_ui()

    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)

        # Model loading section
        model_frame = ttk.LabelFrame(main_frame, text="Model", padding="5")
        model_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        ttk.Label(model_frame, text="Model:").grid(row=0, column=0, padx=5)
        self.model_var = tk.StringVar(value="microsoft/Florence-2-base")
        model_combo = ttk.Combobox(model_frame, textvariable=self.model_var, width=40)
        model_combo['values'] = (
            "microsoft/Florence-2-base",
            "microsoft/Florence-2-large",
            "microsoft/Florence-2-base-ft",
            "microsoft/Florence-2-large-ft",
        )
        model_combo.grid(row=0, column=1, padx=5)

        self.load_model_btn = ttk.Button(model_frame, text="Load Model", command=self.load_model_thread)
        self.load_model_btn.grid(row=0, column=2, padx=5)

        self.model_status = ttk.Label(model_frame, text="Model not loaded", foreground="red")
        self.model_status.grid(row=0, column=3, padx=5)

        # Image section
        image_frame = ttk.LabelFrame(main_frame, text="Image", padding="5")
        image_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        ttk.Button(image_frame, text="Load Image", command=self.load_image).grid(row=0, column=0, padx=5)
        self.image_path_label = ttk.Label(image_frame, text="No image loaded")
        self.image_path_label.grid(row=0, column=1, padx=5, sticky=tk.W)

        # Content area
        content_frame = ttk.Frame(main_frame)
        content_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        content_frame.columnconfigure(0, weight=1)
        content_frame.columnconfigure(1, weight=1)
        content_frame.rowconfigure(0, weight=1)

        # Left panel
        left_panel = ttk.Frame(content_frame)
        left_panel.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        left_panel.rowconfigure(3, weight=1)

        # Task selection
        task_frame = ttk.LabelFrame(left_panel, text="Task Selection", padding="5")
        task_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=5)

        self.task_var = tk.StringVar(value="<CAPTION>")
        tasks = [
            ("<CAPTION>", "Caption"),
            ("<DETAILED_CAPTION>", "Detailed Caption"),
            ("<MORE_DETAILED_CAPTION>", "More Detailed Caption"),
            ("<OD>", "Object Detection"),
            ("<DENSE_REGION_CAPTION>", "Dense Region Caption"),
            ("<REGION_PROPOSAL>", "Region Proposal"),
            ("<OCR>", "OCR"),
            ("<OCR_WITH_REGION>", "OCR with Region"),
            ("<CAPTION_TO_PHRASE_GROUNDING>", "Caption to Phrase Grounding"),
        ]
        for i, (task_code, task_name) in enumerate(tasks):
            ttk.Radiobutton(task_frame, text=task_name, variable=self.task_var, value=task_code).grid(
                row=i, column=0, sticky=tk.W, padx=5, pady=2
            )

        # Text input
        input_frame = ttk.LabelFrame(left_panel, text="Text Input (for Caption to Phrase Grounding)", padding="5")
        input_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)
        self.text_input = tk.Text(input_frame, height=3, width=40)
        self.text_input.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=5, pady=5)

        # Run button
        self.run_btn = ttk.Button(left_panel, text="Run Inference", command=self.run_inference_thread, state=tk.DISABLED)
        self.run_btn.grid(row=2, column=0, pady=10)

        # Results area
        results_frame = ttk.LabelFrame(left_panel, text="Results", padding="5")
        results_frame.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        results_frame.rowconfigure(0, weight=1)
        results_frame.columnconfigure(0, weight=1)

        self.results_text = scrolledtext.ScrolledText(results_frame, width=50, height=20)
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Right panel - Image display
        right_panel = ttk.Frame(content_frame)
        right_panel.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        right_panel.rowconfigure(0, weight=1)
        right_panel.columnconfigure(0, weight=1)

        canvas_frame = ttk.LabelFrame(right_panel, text="Image Display", padding="5")
        canvas_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)

        self.image_canvas = tk.Canvas(canvas_frame, bg="gray")
        h_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.image_canvas.xview)
        v_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.image_canvas.yview)
        self.image_canvas.configure(xscrollcommand=h_scrollbar.set, yscrollcommand=v_scrollbar.set)
        self.image_canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        h_scrollbar.grid(row=1, column=0, sticky=(tk.W, tk.E))
        v_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))

        button_frame = ttk.Frame(right_panel)
        button_frame.grid(row=1, column=0, pady=5)
        ttk.Button(button_frame, text="Show Original", command=self.show_original).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Show Result", command=self.show_result).grid(row=0, column=1, padx=5)
        ttk.Button(button_frame, text="Save Result", command=self.save_result).grid(row=0, column=2, padx=5)

    def load_model_thread(self):
        threading.Thread(target=self.load_model, daemon=True).start()

    def load_model(self):
        self.load_model_btn.config(state=tk.DISABLED)
        self.model_status.config(text="Loading model...", foreground="orange")
        self.results_text.insert(tk.END, f"Loading model {self.model_var.get()}...\n")
        self.results_text.see(tk.END)

        try:
            model_name = self.model_var.get()
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=self.torch_dtype,
                trust_remote_code=True,
                attn_implementation="eager",
            ).to(self.device)
            self.model.eval()

            self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

            # PAD/EOS + workaround for Florence-2 cache bug
            tok = self.processor.tokenizer
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            self.model.generation_config.pad_token_id = pad_id
            self.model.generation_config.eos_token_id = tok.eos_token_id
            self.model.config.use_cache = False
            self.model.generation_config.use_cache = False

            self.model_status.config(text=f"Model loaded on {self.device}", foreground="green")
            self.results_text.insert(tk.END, f"Model loaded successfully on {self.device}\n\n")
            self.run_btn.config(state=tk.NORMAL)
        except Exception as e:
            self.model_status.config(text="Failed to load model", foreground="red")
            self.results_text.insert(tk.END, f"Error loading model: {str(e)}\n\n")
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
        finally:
            self.load_model_btn.config(state=tk.NORMAL)
            self.results_text.see(tk.END)

    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif"), ("All files", "*.*")],
        )
        if file_path:
            try:
                self.current_image_pil = Image.open(file_path)
                self.current_image = self.current_image_pil.copy()
                self.result_image = None
                self.image_path_label.config(text=os.path.basename(file_path))
                self.show_original()
                self.results_text.insert(tk.END, f"Loaded image: {os.path.basename(file_path)}\n")
                self.results_text.insert(tk.END, f"Size: {self.current_image_pil.size}\n\n")
                self.results_text.see(tk.END)
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")

    def display_image(self, image):
        canvas_width = self.image_canvas.winfo_width()
        canvas_height = self.image_canvas.winfo_height()
        if canvas_width < 100:
            canvas_width = 800
        if canvas_height < 100:
            canvas_height = 600

        img_width, img_height = image.size
        scale = min(canvas_width / img_width, canvas_height / img_height, 1.0)
        new_w = max(1, int(img_width * scale))
        new_h = max(1, int(img_height * scale))

        resized_image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(resized_image)

        self.image_canvas.delete("all")
        self.image_canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        self.image_canvas.image = photo
        self.image_canvas.configure(scrollregion=self.image_canvas.bbox("all"))

    def show_original(self):
        if self.current_image:
            self.display_image(self.current_image)

    def show_result(self):
        if self.result_image:
            self.display_image(self.result_image)
        else:
            messagebox.showinfo("Info", "No result image available")

    def save_result(self):
        if self.result_image:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")],
            )
            if file_path:
                self.result_image.save(file_path)
                messagebox.showinfo("Success", "Image saved successfully")
        else:
            messagebox.showinfo("Info", "No result image available")

    def run_inference_thread(self):
        threading.Thread(target=self.run_inference, daemon=True).start()

    def run_inference(self):
        if self.model is None or self.processor is None:
            messagebox.showerror("Error", "Please load a model first")
            return
        if self.current_image_pil is None:
            messagebox.showerror("Error", "Please load an image first")
            return

        self.run_btn.config(state=tk.DISABLED)
        self.results_text.insert(tk.END, "\n" + "=" * 50 + "\n")
        self.results_text.insert(tk.END, f"Running task: {self.task_var.get()}\n")
        self.results_text.insert(tk.END, "=" * 50 + "\n")
        self.results_text.see(tk.END)

        try:
            task = self.task_var.get()
            text_input = self.text_input.get("1.0", tk.END).strip()
            if task == "<CAPTION_TO_PHRASE_GROUNDING>" and not text_input:
                messagebox.showwarning("Warning", "Provide text input for Caption to Phrase Grounding")
                self.run_btn.config(state=tk.NORMAL)
                return

            prompt = task + text_input if (task == "<CAPTION_TO_PHRASE_GROUNDING>" and text_input) else task
            image = self.current_image_pil.convert("RGB")

            self.results_text.insert(tk.END, "Processing inputs...\n")

            inputs = self.processor(text=prompt, images=image, return_tensors="pt")
            moved = {}
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    if k == "pixel_values":
                        moved[k] = v.to(self.device, dtype=self.torch_dtype)
                    else:
                        moved[k] = v.to(self.device)
                else:
                    moved[k] = v

            self.results_text.insert(tk.END, f"Input keys: {list(moved.keys())}\n")
            self.results_text.insert(tk.END, f"input_ids shape: {moved['input_ids'].shape}\n")
            self.results_text.insert(tk.END, f"pixel_values shape: {moved['pixel_values'].shape}\n")
            self.results_text.insert(tk.END, "Generating...\n")
            self.results_text.see(tk.END)

            with torch.inference_mode():
                generated_ids = self.model.generate(
                    **moved,
                    max_new_tokens=512,
                    do_sample=False,
                    num_beams=1,
                    use_cache=False,  # critical workaround
                    eos_token_id=self.model.generation_config.eos_token_id,
                    pad_token_id=self.model.generation_config.pad_token_id,
                )

            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed_answer = self.processor.post_process_generation(
                generated_text,
                task=task,
                image_size=(self.current_image_pil.width, self.current_image_pil.height),
            )

            self.results_text.insert(tk.END, "\nResults:\n")
            self.results_text.insert(tk.END, f"{parsed_answer}\n\n")
            self.results_text.see(tk.END)

            self.visualize_results(task, parsed_answer)

        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            self.results_text.insert(tk.END, f"\nError: {str(e)}\n")
            self.results_text.insert(tk.END, f"Details:\n{error_details}\n")
            self.results_text.see(tk.END)
            messagebox.showerror("Error", f"Inference failed: {str(e)}")
        finally:
            self.run_btn.config(state=tk.NORMAL)

    def visualize_results(self, task, results):
        if task in ["<OD>", "<DENSE_REGION_CAPTION>", "<REGION_PROPOSAL>", "<CAPTION_TO_PHRASE_GROUNDING>"]:
            data = results.get(task, {}) if isinstance(results, dict) else {}
            bboxes = data.get("bboxes", [])
            labels = data.get("labels", [])

            if bboxes:
                img = self.current_image_pil.copy()
                draw = ImageDraw.Draw(img)
                try:
                    font = ImageFont.truetype("arial.ttf", 20)
                except:
                    font = ImageFont.load_default()

                for i, bbox in enumerate(bboxes):
                    x1, y1, x2, y2 = bbox
                    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                    if i < len(labels) and labels[i]:
                        text = labels[i]
                        tx, ty = x1, y1
                        bbox_text = draw.textbbox((tx, ty), text, font=font)
                        draw.rectangle(bbox_text, fill="red")
                        draw.text((tx, ty), text, fill="white", font=font)

                self.result_image = img
                self.show_result()
                self.results_text.insert(tk.END, f"Visualized {len(bboxes)} detections\n")
                self.results_text.see(tk.END)

        elif task == "<OCR_WITH_REGION>":
            data = results.get(task, {}) if isinstance(results, dict) else {}
            quad_boxes = data.get("quad_boxes", [])
            labels = data.get("labels", [])

            if quad_boxes:
                img = self.current_image_pil.copy()
                draw = ImageDraw.Draw(img)
                try:
                    font = ImageFont.truetype("arial.ttf", 16)
                except:
                    font = ImageFont.load_default()

                for i, quad in enumerate(quad_boxes):
                    points = [(quad[j], quad[j + 1]) for j in range(0, 8, 2)]
                    draw.polygon(points, outline="blue", width=2)
                    if i < len(labels) and labels[i]:
                        x, y = points[0]
                        text = labels[i]
                        bbox_text = draw.textbbox((x, y - 20), text, font=font)
                        draw.rectangle(bbox_text, fill="blue")
                        draw.text((x, y - 20), text, fill="white", font=font)

                self.result_image = img
                self.show_result()
                self.results_text.insert(tk.END, f"Visualized {len(quad_boxes)} OCR regions\n")
                self.results_text.see(tk.END)

def main():
    root = tk.Tk()
    app = Florence2GUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
