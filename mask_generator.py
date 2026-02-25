import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import os
import torch
from spandrel import ModelLoader, ImageModelDescriptor

class MaskGenerator:
    def __init__(self, root):
        self.root = root
        self.root.title("Generador y Aplicador de Máscaras - IA Upscale & Compare")
        self.root.geometry("1400x950")
        self.root.minsize(1100, 750)
        self.root.configure(bg="#2b2b2b")
        
        self.original_img = None
        self.mask_img = None
        self.target_img = None
        self.result_img = None
        self.models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MODELS")
        # Inicialización de Dispositivo
        self.device_type = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(self.device_type)
        print(f"Usando dispositivo inicial: {self.device}")
        
        # Variables para el Visor de Comparación
        self.viewer_zoom = 1.0
        self.viewer_offset_x = 0
        self.viewer_offset_y = 0
        self.viewer_slider_ratio = 0.5
        self.viewer_last_mouse_x = 0
        self.viewer_last_mouse_y = 0
        self.is_dragging_slider = False
        self.is_panning = False
        self.is_interacting = False  # Nueva bandera para optimización
        self.current_model = None    # Cache del modelo IA
        self.current_model_name = ""
        # Temp dir for comparison
        self.temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_viewer")
        if not os.path.exists(self.temp_dir):
            os.makedirs(self.temp_dir)
            
        # Imágenes optimizadas para el visor
        self.viewer_img_left = None
        self.viewer_img_right = None
        
        # Variables para Modo Lotes
        self.batch_input_dir = ""
        self.batch_output_dir = ""
        self.batch_external_dir = ""
        self.batch_use_external = tk.BooleanVar(value=False)
        self.batch_stop_event = False
        
        self.setup_ui()
        
    def setup_ui(self):
        """Configura la interfaz con pestañas"""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Pestaña 1: Modo Individual
        self.tab_single = tk.Frame(self.notebook, bg="#2b2b2b")
        self.notebook.add(self.tab_single, text="  Modo Individual  ")
        self.setup_single_mode()
        
        # Pestaña 2: Modo Lotes
        self.tab_batch = tk.Frame(self.notebook, bg="#2b2b2b")
        self.notebook.add(self.tab_batch, text="  Modo Lotes (Batch)  ")
        self.setup_batch_mode()
        
        # Actualizar listas de modelos (una vez creados ambos modos)
        self.update_model_list()
        
    def setup_single_mode(self):
        """Configura la UI del modo individual (código original refactorizado)"""
        # Frame superior para botones - Fila 1
        top_frame = tk.Frame(self.tab_single, bg="#2b2b2b", pady=5)
        top_frame.pack(fill=tk.X)
        
        # Fila 2 para modelos y escalado para mejor organización
        bottom_toolbar = tk.Frame(self.tab_single, bg="#2b2b2b", pady=5)
        bottom_toolbar.pack(fill=tk.X)
        
        # Botones Fila 1
        btn_load = tk.Button(top_frame, text="1. Cargar IMG con Alpha", command=self.load_image,
                            bg="#4a4a4a", fg="white", font=("Arial", 9, "bold"), 
                            padx=10, pady=6, relief=tk.FLAT, cursor="hand2")
        btn_load.pack(side=tk.LEFT, padx=3)
        
        btn_load_target = tk.Button(top_frame, text="2. Cargar IMG Destino", command=self.load_target_image,
                            bg="#4a4a4a", fg="white", font=("Arial", 9, "bold"),
                            padx=10, pady=6, relief=tk.FLAT, cursor="hand2")
        btn_load_target.pack(side=tk.LEFT, padx=3)
        
        btn_apply = tk.Button(top_frame, text="3. Aplicar Máscara", command=self.apply_mask,
                            bg="#2d7a2d", fg="white", font=("Arial", 9, "bold"),
                            padx=10, pady=6, relief=tk.FLAT, cursor="hand2")
        btn_apply.pack(side=tk.LEFT, padx=3)
        
        btn_save_mask = tk.Button(top_frame, text="Guardar Máscara", command=self.save_mask,
                            bg="#4a4a4a", fg="white", font=("Arial", 9),
                            padx=10, pady=6, relief=tk.FLAT, cursor="hand2")
        btn_save_mask.pack(side=tk.LEFT, padx=3)
        
        btn_save_result = tk.Button(top_frame, text="Guardar Resultado", command=self.save_result,
                            bg="#1a5f7a", fg="white", font=("Arial", 9, "bold"),
                            padx=10, pady=6, relief=tk.FLAT, cursor="hand2")
        btn_save_result.pack(side=tk.LEFT, padx=3)
        
        # Botón Toggle GPU/CPU
        self.btn_device_text = "Modo: GPU (CUDA)" if self.device_type == "cuda" else "Modo: CPU"
        self.btn_device_bg = "#2d7a2d" if self.device_type == "cuda" else "#777777"
        
        self.btn_device = tk.Button(top_frame, text=self.btn_device_text, command=self.toggle_device,
                                    bg=self.btn_device_bg, fg="white", font=("Arial", 9, "bold"),
                                    padx=10, pady=6, relief=tk.FLAT, cursor="hand2")
        self.btn_device.pack(side=tk.RIGHT, padx=10)
        
        # Botones Fila 2
        tk.Label(bottom_toolbar, text="Modelo IA:", bg="#2b2b2b", fg="white", font=("Arial", 9)).pack(side=tk.LEFT, padx=(5, 2))
        self.model_var = tk.StringVar()
        self.combo_models = ttk.Combobox(bottom_toolbar, textvariable=self.model_var, state="readonly", width=30)
        self.combo_models.pack(side=tk.LEFT, padx=5)
        
        btn_upscale = tk.Button(bottom_toolbar, text="Escalar y Aplicar Máscara", command=self.upscale_original,
                             bg="#7c3aed", fg="white", font=("Arial", 9, "bold"),
                             padx=15, pady=6, relief=tk.FLAT, cursor="hand2")
        btn_upscale.pack(side=tk.LEFT, padx=5)
        
        # Frame para las imágenes (4 columnas)
        images_frame = tk.Frame(self.tab_single, bg="#2b2b2b")
        images_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Configurar grid
        for i in range(4):
            images_frame.columnconfigure(i, weight=1)
        
        # 1. Imagen original
        frame1 = tk.Frame(images_frame, bg="#1e1e1e", relief=tk.SOLID, bd=1)
        frame1.grid(row=0, column=0, sticky="nsew", padx=3)
        tk.Label(frame1, text="1. Original", bg="#1e1e1e", fg="white",
                font=("Arial", 10, "bold"), pady=3).pack()
        self.canvas_original = tk.Canvas(frame1, bg="#1e1e1e", highlightthickness=0)
        self.canvas_original.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 2. Máscara
        frame2 = tk.Frame(images_frame, bg="#1e1e1e", relief=tk.SOLID, bd=1)
        frame2.grid(row=0, column=1, sticky="nsew", padx=3)
        tk.Label(frame2, text="2. Máscara", bg="#1e1e1e", fg="white",
                font=("Arial", 10, "bold"), pady=3).pack()
        self.canvas_mask = tk.Canvas(frame2, bg="#1e1e1e", highlightthickness=0)
        self.canvas_mask.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 3. Imagen destino
        frame3 = tk.Frame(images_frame, bg="#1e1e1e", relief=tk.SOLID, bd=1)
        frame3.grid(row=0, column=2, sticky="nsew", padx=3)
        tk.Label(frame3, text="3. IMG Destino", bg="#1e1e1e", fg="white",
                font=("Arial", 10, "bold"), pady=3).pack()
        self.canvas_target = tk.Canvas(frame3, bg="#1e1e1e", highlightthickness=0)
        self.canvas_target.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 4. Resultado
        frame4 = tk.Frame(images_frame, bg="#1e1e1e", relief=tk.SOLID, bd=1)
        frame4.grid(row=0, column=3, sticky="nsew", padx=3)
        tk.Label(frame4, text="4. Resultado", bg="#1e1e1e", fg="#4ade80",
                font=("Arial", 10, "bold"), pady=3).pack()
        self.canvas_result = tk.Canvas(frame4, bg="#1e1e1e", highlightthickness=0)
        self.canvas_result.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # --- NUEVO: Visor de Comparación Inferior ---
        compare_frame = tk.Frame(self.tab_single, bg="#1e1e1e", relief=tk.RAISED, bd=2)
        compare_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        tk.Label(compare_frame, text="VISOR DE COMPARACIÓN INTERACTIVO (Original Izq. | Resultado Der.) - Rueda: Zoom | Botón Izq: Arrastrar Imagen o Slider | Click Der: Pan", 
                 bg="#1e1e1e", fg="#fbbf24", font=("Arial", 10, "bold")).pack(fill=tk.X)
        
        self.canvas_viewer = tk.Canvas(compare_frame, bg="#111111", highlightthickness=0, cursor="cross")
        self.canvas_viewer.pack(fill=tk.BOTH, expand=True)
        
        # Eventos del Visor
        self.canvas_viewer.bind("<Configure>", lambda e: self.refresh_viewer())
        self.canvas_viewer.bind("<Motion>", self.on_viewer_motion)
        self.canvas_viewer.bind("<ButtonPress-1>", self.on_viewer_click)
        self.canvas_viewer.bind("<ButtonRelease-1>", self.on_viewer_release)
        self.canvas_viewer.bind("<MouseWheel>", self.on_viewer_scroll) # Windows
        self.canvas_viewer.bind("<Button-4>", self.on_viewer_scroll)   # Linux
        self.canvas_viewer.bind("<Button-5>", self.on_viewer_scroll)   # Linux
        self.canvas_viewer.bind("<ButtonPress-3>", self.start_pan)
        self.canvas_viewer.bind("<B3-Motion>", self.do_pan)
        self.canvas_viewer.bind("<ButtonRelease-3>", self.stop_pan)
        
    def setup_batch_mode(self):
        """Configura la UI del modo lotes"""
        # Contenedor principal con padding
        main_container = tk.Frame(self.tab_batch, bg="#2b2b2b", padx=20, pady=20)
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # SELECCIÓN DE CARPETAS
        folder_frame = tk.LabelFrame(main_container, text=" Configuración de Carpetas ", bg="#2b2b2b", fg="white", font=("Arial", 11, "bold"), 
                                   padx=15, pady=15, relief=tk.GROOVE)
        folder_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Input Folder
        tk.Label(folder_frame, text="Carpeta Origen (IMGs con Alpha):", bg="#2b2b2b", fg="#cccccc", font=("Arial", 10)).grid(row=0, column=0, sticky="w", pady=5)
        self.lbl_batch_input = tk.Label(folder_frame, text="No seleccionada", bg="#1e1e1e", fg="#fbbf24", width=60, anchor="w", padx=5, relief=tk.SUNKEN)
        self.lbl_batch_input.grid(row=0, column=1, padx=10, pady=5)
        tk.Button(folder_frame, text="Seleccionar...", command=self.select_batch_input, bg="#4a4a4a", fg="white", cursor="hand2").grid(row=0, column=2, padx=5)
        
        # Output Folder
        tk.Label(folder_frame, text="Carpeta Destino (Resultados):", bg="#2b2b2b", fg="#cccccc", font=("Arial", 10)).grid(row=1, column=0, sticky="w", pady=5)
        self.lbl_batch_output = tk.Label(folder_frame, text="No seleccionada", bg="#1e1e1e", fg="#4ade80", width=60, anchor="w", padx=5, relief=tk.SUNKEN)
        self.lbl_batch_output.grid(row=1, column=1, padx=10, pady=5)
        tk.Button(folder_frame, text="Seleccionar...", command=self.select_batch_output, bg="#4a4a4a", fg="white", cursor="hand2").grid(row=1, column=2, padx=5)
        
        # CONFIGURACIÓN
        config_frame = tk.LabelFrame(main_container, text=" Configuración de Proceso ", bg="#2b2b2b", fg="white", font=("Arial", 11, "bold"), 
                                   padx=15, pady=15, relief=tk.GROOVE)
        config_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Opción: Modelo IA vs Carpeta Externa
        mode_frame = tk.Frame(config_frame, bg="#2b2b2b")
        mode_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(mode_frame, text="Modo de Procesamiento:", bg="#2b2b2b", fg="#cccccc").pack(side=tk.LEFT, padx=5)
        
        tk.Radiobutton(mode_frame, text="Usar Modelo IA", variable=self.batch_use_external, value=False,
                       bg="#2b2b2b", fg="white", selectcolor="#4a4a4a", activebackground="#2b2b2b",
                       command=self.toggle_batch_mode_ui).pack(side=tk.LEFT, padx=10)
        
        tk.Radiobutton(mode_frame, text="Usar Carpeta Externa (Mejoradas)", variable=self.batch_use_external, value=True,
                       bg="#2b2b2b", fg="white", selectcolor="#4a4a4a", activebackground="#2b2b2b",
                       command=self.toggle_batch_mode_ui).pack(side=tk.LEFT, padx=10)
        
        # Fila 1: Modelo (se activará/desactivará)
        self.model_row_frame = tk.Frame(config_frame, bg="#2b2b2b")
        self.model_row_frame.pack(fill=tk.X, pady=2)
        tk.Label(self.model_row_frame, text="Modelo de Escalado:", bg="#2b2b2b", fg="white", width=20, anchor="w").pack(side=tk.LEFT, padx=5)
        self.combo_models_batch = ttk.Combobox(self.model_row_frame, textvariable=self.model_var, state="readonly", width=40)
        self.combo_models_batch.pack(side=tk.LEFT, padx=5)
        
        # Fila 2: Carpeta Externa (se activará/desactivará)
        self.external_row_frame = tk.Frame(config_frame, bg="#2b2b2b")
        self.external_row_frame.pack(fill=tk.X, pady=2)
        tk.Label(self.external_row_frame, text="Carpeta Mejoradas:", bg="#2b2b2b", fg="white", width=20, anchor="w").pack(side=tk.LEFT, padx=5)
        self.lbl_batch_external = tk.Label(self.external_row_frame, text="No seleccionada", bg="#1e1e1e", fg="#fbbf24", width=50, anchor="w", padx=5, relief=tk.SUNKEN)
        self.lbl_batch_external.pack(side=tk.LEFT, padx=5)
        self.btn_select_external = tk.Button(self.external_row_frame, text="Seleccionar...", command=self.select_batch_external, bg="#4a4a4a", fg="white", cursor="hand2")
        self.btn_select_external.pack(side=tk.LEFT, padx=5)
        
        # Botón Iniciar (ahora en un frame inferior del config_frame para mejor layout)
        btn_container = tk.Frame(config_frame, bg="#2b2b2b")
        btn_container.pack(fill=tk.X, pady=(10, 0))
        self.btn_start_batch = tk.Button(btn_container, text="INICIAR PROCESO POR LOTES", command=self.run_batch_process,
                                       bg="#7c3aed", fg="white", font=("Arial", 12, "bold"), padx=20, pady=5, cursor="hand2")
        self.btn_start_batch.pack(side=tk.RIGHT, padx=5)
        
        # Inicializar estado de la UI
        self.toggle_batch_mode_ui()
        
        # PROGRESO
        progress_frame = tk.Frame(main_container, bg="#2b2b2b")
        progress_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(progress_frame, text="Progreso:", bg="#2b2b2b", fg="white").pack(anchor="w")
        self.progress_bar = ttk.Progressbar(progress_frame, orient=tk.HORIZONTAL, mode='determinate')
        self.progress_bar.pack(fill=tk.X, pady=5)
        
        # LOG
        log_frame = tk.LabelFrame(main_container, text=" Registro de Eventos ", bg="#2b2b2b", fg="white", font=("Arial", 10))
        log_frame.pack(fill=tk.BOTH, expand=True)
        
        self.log_text = tk.Text(log_frame, bg="#111111", fg="#cccccc", font=("Consolas", 9), height=10)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        yscb = tk.Scrollbar(log_frame, command=self.log_text.yview)
        yscb.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=yscb.set)
        
    def log_message(self, message):
        """Añade un mensaje al log"""
        self.log_text.insert(tk.END, f"{message}\n")
        self.log_text.see(tk.END)
        self.root.update()
        
    def select_batch_input(self):
        folder = filedialog.askdirectory(title="Seleccionar carpeta de origen (IMGs)")
        if folder:
            self.batch_input_dir = folder
            self.lbl_batch_input.config(text=folder)
            
    def select_batch_output(self):
        folder = filedialog.askdirectory(title="Seleccionar carpeta de destino")
        if folder:
            self.batch_output_dir = folder
            self.lbl_batch_output.config(text=folder)
            
    def select_batch_external(self):
        folder = filedialog.askdirectory(title="Seleccionar carpeta de IMGs mejoradas")
        if folder:
            self.batch_external_dir = folder
            self.lbl_batch_external.config(text=folder)
            
    def toggle_batch_mode_ui(self):
        """Activa/Desactiva elementos de la UI según el modo seleccionado"""
        use_external = self.batch_use_external.get()
        
        if use_external:
            # Modo Carpeta Externa
            self.combo_models_batch.config(state="disabled")
            self.lbl_batch_external.config(state="normal")
            self.btn_select_external.config(state="normal")
        else:
            # Modo Modelo IA
            self.combo_models_batch.config(state="readonly")
            self.lbl_batch_external.config(state="disabled")
            self.btn_select_external.config(state="disabled")
            
    def run_batch_process(self):
        """Ejecuta el proceso por lotes"""
        if not self.batch_input_dir or not self.batch_output_dir:
            messagebox.showwarning("Faltan datos", "Por favor selecciona carpeta de origen y destino.")
            return
            
        use_external = self.batch_use_external.get()
        model_name = self.model_var.get()
        
        if use_external:
            if not self.batch_external_dir:
                messagebox.showwarning("Faltan datos", "Por favor selecciona la carpeta de imágenes mejoradas externas.")
                return
        else:
            if not model_name:
                messagebox.showwarning("Faltan datos", "Selecciona un modelo.")
                return
            
        # Listar imágenes
        valid_exts = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
        files = [f for f in os.listdir(self.batch_input_dir) if f.lower().endswith(valid_exts)]
        
        if not files:
            messagebox.showwarning("Vacio", "No se encontraron IMGs en la carpeta de origen.")
            return
            
        if not messagebox.askyesno("Confirmar", f"Se procesarán {len(files)} IMGs.\n¿Continuar?"):
            return
            
        # Preparar UI
        self.btn_start_batch.config(state=tk.DISABLED, text="PROCESANDO...")
        self.progress_bar['maximum'] = len(files)
        self.progress_bar['value'] = 0
        self.log_text.delete(1.0, tk.END)
        self.log_message(f"Iniciando proceso por lotes: {len(files)} IMGs.")
        
        if use_external:
            self.log_message(f"Modo: Carpeta Externa")
            self.log_message(f"Carpeta: {self.batch_external_dir}")
        else:
            self.log_message(f"Modo: Modelo IA ({model_name})")
            self.log_message(f"Dispositivo: {self.device}")
        
        try:
            model = None
            if not use_external:
                # Cargar modelo una sola vez
                model_path = os.path.join(self.models_dir, model_name)
                self.log_message(f"Cargando modelo...")
                loader = ModelLoader()
                model = loader.load_from_file(model_path)
                model.to(self.device)
                model.eval()
                self.log_message("Modelo cargado correctamente.")
            
            successful = 0
            
            for i, filename in enumerate(files):
                file_path = os.path.join(self.batch_input_dir, filename)
                self.log_message(f"[{i+1}/{len(files)}] Procesando: {filename}...")
                
                try:
                    # 1. Cargar imagen origen (con Alpha)
                    img = Image.open(file_path)
                    if img.mode != 'RGBA':
                        img = img.convert('RGBA')
                        
                    # 2. Crear Máscara desde Alpha original
                    alpha = np.array(img.split()[-1], dtype=np.float32)
                    alpha_normalized = alpha / 255.0
                    mask_array = (alpha_normalized * 255).astype(np.uint8)
                    mask_img = Image.fromarray(mask_array, mode='L')
                    
                    # 3. Obtener Imagen Mejorada (Upscale o Externa)
                    enhanced_img = None
                    
                    if use_external:
                        # Buscar en carpeta externa
                        external_path = os.path.join(self.batch_external_dir, filename)
                        # Intentar con .png si el origen es .jpg pero la externa es .png
                        if not os.path.exists(external_path):
                            base_name = os.path.splitext(filename)[0]
                            for ext in valid_exts:
                                potential_path = os.path.join(self.batch_external_dir, base_name + ext)
                                if os.path.exists(potential_path):
                                    external_path = potential_path
                                    break
                                    
                        if os.path.exists(external_path):
                            enhanced_img = Image.open(external_path)
                        else:
                            self.log_message(f"   ERROR: No se encontró '{filename}' en carpeta externa.")
                            continue
                    else:
                        # Escalar con Modelo IA
                        # Preparar tensor
                        img_rgb = img.convert('RGB')
                        img_tensor = torch.from_numpy(np.array(img_rgb)).permute(2, 0, 1).float() / 255.0
                        img_tensor = img_tensor.unsqueeze(0).to(self.device)
                        
                        with torch.no_grad():
                            output_tensor = model(img_tensor)
                            
                        # Post-proceso tensor
                        output_tensor = output_tensor.squeeze(0).cpu().clamp(0, 1).permute(1, 2, 0).numpy()
                        enhanced_img = Image.fromarray((output_tensor * 255).astype(np.uint8))
                        
                        # Limpiar memoria por cada imagen
                        del img_tensor
                        del output_tensor
                        if self.device_type == "cuda":
                            torch.cuda.empty_cache()
                    
                    # 4. Aplicar Máscara a la imagen mejorada
                    if enhanced_img:
                        target_width, target_height = enhanced_img.size
                        mask_resized = mask_img.resize((target_width, target_height), Image.Resampling.LANCZOS)
                        mask_array_final = np.array(mask_resized, dtype=np.float32) / 255.0
                        
                        target_array = np.array(enhanced_img.convert('RGB'))
                        alpha_channel = (mask_array_final * 255).astype(np.uint8)
                        
                        result_array = np.dstack((target_array, alpha_channel))
                        result_img = Image.fromarray(result_array.astype(np.uint8), 'RGBA')
                        
                        # 5. Guardar
                        save_path = os.path.join(self.batch_output_dir, filename)
                        if save_path.lower().endswith(('.jpg', '.jpeg')):
                             save_path = os.path.splitext(save_path)[0] + ".png"
                             
                        result_img.save(save_path)
                        self.log_message("   -> Guardado OK")
                        successful += 1
                    
                except Exception as e:
                    self.log_message(f"   ERROR: {str(e)}")
                    print(f"Error procesando {filename}: {e}")
                    
                # Actualizar barra
                self.progress_bar['value'] = i + 1
                self.root.update()
                
            messagebox.showinfo("Proceso Completo", f"Proceso finalizado.\nExitosos: {successful}\nErrores: {len(files) - successful}")
            self.log_message("=== FINALIZADO ===")
            
        except Exception as e:
            messagebox.showerror("Error Fatal", f"Error en el proceso general: {e}")
            self.log_message(f"ERROR FATAL: {e}")
        finally:
            self.btn_start_batch.config(state=tk.NORMAL, text="INICIAR PROCESO POR LOTES")
        
    def toggle_device(self):
        """Cambia entre modo GPU (CUDA) y CPU"""
        if self.device_type == "cuda":
            # Cambiar a CPU
            self.device_type = "cpu"
            self.btn_device.config(text="Modo: CPU", bg="#777777")
        else:
            # Intentar cambiar a GPU
            if torch.cuda.is_available():
                self.device_type = "cuda"
                self.btn_device.config(text="Modo: GPU (CUDA)", bg="#2d7a2d")
            else:
                self.device_type = "cpu" # Asegurar por si acaso
                self.btn_device.config(text="Modo: CPU (No GPU)", bg="#777777")
                messagebox.showwarning("Aviso", "No se detectó una GPU NVIDIA con CUDA disponible.")
                return
        
        self.device = torch.device(self.device_type)
        print(f"Dispositivo cambiado a: {self.device}")
        
    def save_temp_comparison(self):
        """Guarda las IMGs en la carpeta temporal y las carga para el visor"""
        try:
            # Rutas temporales
            path_left = os.path.join(self.temp_dir, "original_temp.png")
            path_right = os.path.join(self.temp_dir, "result_temp.png")
            
            # Guardar Original (Left)
            if self.original_img:
                self.original_img.save(path_left)
                # Cargar optimizado
                self.viewer_img_left = Image.open(path_left).convert("RGBA")
            else:
                self.viewer_img_left = None
                
            # Guardar Resultado (Right) - si no hay resultado, usar original
            if self.result_img:
                self.result_img.save(path_right)
                self.viewer_img_right = Image.open(path_right).convert("RGBA")
            elif self.original_img:
                self.viewer_img_right = self.viewer_img_left.copy()
            else:
                self.viewer_img_right = None
                
            self.refresh_viewer()
            
        except Exception as e:
            print(f"Error guardando temporales: {e}")

    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Seleccionar IMG con transparencia",
            filetypes=[("IMGs PNG", "*.png"), ("Todas las IMGs", "*.png *.gif *.webp")]
        )
        
        if not file_path:
            return
        
        try:
            img = Image.open(file_path)
            
            if img.mode not in ('RGBA', 'LA'):
                messagebox.showwarning("Advertencia", 
                    "La IMG no tiene canal de transparencia. Se convertirá a RGBA.")
                img = img.convert('RGBA')
            
            self.original_img = img
            # Guardar nombre base del archivo para usarlo al guardar
            self.original_filename = os.path.splitext(os.path.basename(file_path))[0]
            self.mask_img = self.create_high_quality_mask(img)
            
            self.display_image(self.canvas_original, self.original_img, 'original')
            self.display_image(self.canvas_mask, self.mask_img, 'mask')
            
            messagebox.showinfo("Éxito", "IMG y máscara cargadas correctamente.")
            
            # Actualizar visor con temporales
            self.save_temp_comparison()
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar la imagen:\n{str(e)}")
            
    def update_model_list(self):
        """Actualiza la lista de modelos disponibles en la carpeta MODELS"""
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)
            
        models = [f for f in os.listdir(self.models_dir) if f.endswith(('.pth', '.safetensors', '.ckpt'))]
        
        # Actualizar dropdown modo individual
        if hasattr(self, 'combo_models'):
            self.combo_models['values'] = models
            if models:
                self.combo_models.current(0)
                
        # Actualizar dropdown modo lotes
        if hasattr(self, 'combo_models_batch'):
            self.combo_models_batch['values'] = models
            if models and not self.combo_models_batch.get():
                self.combo_models_batch.current(0)
            
    def upscale_original(self):
        """Escala la IMG original usando el modelo de IA seleccionado"""
        if self.original_img is None:
            messagebox.showwarning("Advertencia", "Primero debes cargar la IMG con alpha.")
            return
            
        model_name = self.model_var.get()
        if not model_name:
            messagebox.showwarning("Advertencia", "Selecciona un modelo de la lista.")
            return
            
        model_path = os.path.join(self.models_dir, model_name)
        
        try:
            # Limpiar memoria antes de empezar
            if self.device_type == "cuda":
                torch.cuda.empty_cache()
                
            print(f"Cargando/Preparando modelo: {model_name}...")
            
            # Cargar modelo solo si es diferente al actual
            if self.current_model_name != model_name:
                loader = ModelLoader()
                self.current_model = loader.load_from_file(model_path)
                self.current_model.to(self.device)
                self.current_model.eval()
                self.current_model_name = model_name
            
            # Preparar IMG (quitar alpha para el escalado si el modelo no lo soporta)
            img_rgb = self.original_img.convert('RGB')
            img_tensor = torch.from_numpy(np.array(img_rgb)).permute(2, 0, 1).float() / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(self.device)
            
            print(f"Escalando IMG...")
            with torch.no_grad():
                output_tensor = self.current_model(img_tensor)
            
            # Convertir de vuelta a PIL
            output_tensor = output_tensor.squeeze(0).cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            output_img = Image.fromarray((output_tensor * 255).astype(np.uint8))
            
            # Limpiar tensores explícitamente
            del img_tensor
            del output_tensor
            if self.device_type == "cuda":
                torch.cuda.empty_cache()
                
            # Actualizar IMG destino
            self.target_img = output_img.convert('RGBA')
            self.display_image(self.canvas_target, self.target_img, 'target')
            
            # Aplicar máscara automáticamente después de escalar
            print("Aplicando máscara automáticamente...")
            self.apply_mask()
            
        except torch.cuda.OutOfMemoryError:
            if self.device_type == "cuda":
                torch.cuda.empty_cache()
            messagebox.showerror("Error de Memoria (OOM)", 
                "Tu tarjeta gráfica se ha quedado sin memoria para procesar esta IMG con un modelo x4.\n\n"
                "Sugerencias:\n- Cierra otros programas que usen la GPU.\n- Usa un modelo x2.\n- Reduce el tamaño de la IMG original.")
        except Exception as e:
            messagebox.showerror("Error", f"Error durante el escalado:\n{str(e)}")
            import traceback
            traceback.print_exc()
    
    def load_target_image(self):
        if self.mask_img is None:
            messagebox.showwarning("Advertencia", "Primero debes cargar la IMG con alpha.")
            return
        
        file_path = filedialog.askopenfilename(
            title="Seleccionar IMG destino",
            filetypes=[("Todas las IMGs", "*.png *.jpg *.jpeg *.webp *.bmp")]
        )
        
        if not file_path:
            return
        
        try:
            img = Image.open(file_path)
            
            # Convertir a RGBA para trabajar con transparencia
            if img.mode != 'RGBA':
                img = img.convert('RGBA')
            
            self.target_img = img
            self.display_image(self.canvas_target, self.target_img, 'target')
            
            messagebox.showinfo("Éxito", f"IMG destino cargada.\nResolución: {img.width}x{img.height}")
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar la IMG destino:\n{str(e)}")
    
    def create_high_quality_mask(self, img):
        """Crea una máscara de alta calidad a partir del canal alpha"""
        if img.mode != 'RGBA':
            img = img.convert('RGBA')
        
        alpha = np.array(img.split()[-1], dtype=np.float32)
        alpha_normalized = alpha / 255.0
        mask_array = (alpha_normalized * 255).astype(np.uint8)
        mask = Image.fromarray(mask_array, mode='L')
        
        return mask
    
    def apply_mask(self):
        """Aplica la máscara a la IMG destino con la mejor calidad posible"""
        if self.mask_img is None:
            messagebox.showwarning("Advertencia", "Primero debes cargar la IMG con alpha.")
            return
        
        if self.target_img is None:
            messagebox.showwarning("Advertencia", "Primero debes cargar la IMG destino.")
            return
        
        try:
            # Obtener dimensiones de la IMG destino
            target_width, target_height = self.target_img.size
            
            # Redimensionar la máscara a la resolución de la IMG destino con máxima calidad
            mask_resized = self.mask_img.resize(
                (target_width, target_height), 
                Image.Resampling.LANCZOS
            )
            
            # Convertir máscara a array numpy
            mask_array = np.array(mask_resized, dtype=np.float32) / 255.0
            
            # Obtener los canales RGB de la IMG destino
            target_rgb = self.target_img.convert('RGB')
            target_array = np.array(target_rgb)
            
            # Crear el canal alpha: donde la máscara es negra (0) = transparente (0)
            # donde la máscara es blanca (255) = opaco (255)
            alpha_channel = (mask_array * 255).astype(np.uint8)
            
            # Crear IMG RGBA combinando RGB de destino + alpha de máscara
            result_array = np.dstack((target_array, alpha_channel))
            
            # Crear IMG PIL
            self.result_img = Image.fromarray(result_array.astype(np.uint8), 'RGBA')
            
            # Mostrar resultado
            self.display_image(self.canvas_result, self.result_img, 'result')
            
            messagebox.showinfo("Éxito", 
                f"Máscara aplicada correctamente.\nResolución final: {target_width}x{target_height}")
            
            # Actualizar visor con temporales
            self.save_temp_comparison()
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo aplicar la máscara:\n{str(e)}")
        
        # Actualizar visor de comparación (opcional ya que save_temp_comparison lo llama)
        # self.refresh_viewer()
    
    # --- Métodos del Visor de Comparación (Optimizado) ---
    
    def refresh_viewer(self):
        """Dibuja la comparación interactiva usando Renderizado por Viewport (Optimización 3.0: Temporales + Dynamic Quality)"""
        # Usar las IMGs cargadas desde temporales
        orig_img = self.viewer_img_left
        res_img = self.viewer_img_right
        
        if orig_img is None or self.canvas_viewer.winfo_width() <= 1:
            return
            
        cw = self.canvas_viewer.winfo_width()
        ch = self.canvas_viewer.winfo_height()
        
        # IMG base para dimensiones (usar resultado si existe, sino original)
        base_img = res_img if res_img else orig_img
        img_w, img_h = base_img.size
        
        # 1. Calcular transformarción de vista
        fit_scale = min(cw / img_w, ch / img_h) * 0.9
        scale = fit_scale * self.viewer_zoom
        
        # Tamaño total proyectado
        rw = int(img_w * scale)
        rh = int(img_h * scale)
        
        # Posición del top-left de la IMG en el canvas
        rx = (cw - rw) // 2 + self.viewer_offset_x
        ry = (ch - rh) // 2 + self.viewer_offset_y
        
        # 2. Calcular área visible (Viewport Clipping)
        vx1 = max(0, rx)
        vy1 = max(0, ry)
        vx2 = min(cw, rx + rw)
        vy2 = min(ch, ry + rh)
        
        vw = vx2 - vx1
        vh = vy2 - vy1
        
        if vw <= 0 or vh <= 0:
            self.canvas_viewer.delete("all")
            return
 
        try:
            # 3. Mapear Viewport a Coordenadas de IMG (CROP SOURCE)
            # Qué píxeles de la IMG original corresponden a lo que vemos
            ix1 = (vx1 - rx) / scale
            iy1 = (vy1 - ry) / scale
            ix2 = (vx2 - rx) / scale
            iy2 = (vy2 - ry) / scale
            
            # Asegurar límites para evitar errores de precisión decimal
            ix1, iy1 = max(0, ix1), max(0, iy1)
            ix2, iy2 = min(img_w, ix2), min(img_h, iy2)
            
            crop_box = (ix1, iy1, ix2, iy2)
            
            # OPTIMIZACIÓN: Elegir método de reescalado según interacción
            # Si se está interactuando (drag/zoom) usar NEAREST (rápido), si no LANCZOS (calidad)
            resample_method = Image.Resampling.NEAREST if self.is_interacting else Image.Resampling.LANCZOS
            
            # 4. Procesar fragmentos visibles
            # Antes (Original)
            # Asegurar tamaño si difieren (aunque en comparación deberían ser iguales o ajustados)
            if orig_img.size != base_img.size:
               orig_used = orig_img.resize(base_img.size, Image.Resampling.NEAREST)
            else:
               orig_used = orig_img
            
            before_crop = orig_used.crop(crop_box)
            before_view = before_crop.resize((vw, vh), resample_method)
            
            # Después (Resultado)
            after_source = res_img if res_img else orig_used
            after_crop = after_source.crop(crop_box)
            after_view = after_crop.resize((vw, vh), resample_method)
            
            # 5. Composición con Slider
            # Posición del slider en el canvas
            slider_canvas_x = rx + int(rw * self.viewer_slider_ratio)
            
            # Crear composición final del tamaño del viewport visible
            combined = Image.new("RGBA", (vw, vh))
            
            # Calcular dónde cae el slider relativo al viewport (0 a vw)
            slider_rel_x = slider_canvas_x - vx1
            
            # Parte Izquierda (Original)
            if slider_rel_x > 0:
                clip_l = min(slider_rel_x, vw)
                combined.paste(before_view.crop((0, 0, clip_l, vh)), (0, 0))
            
            # Parte Derecha (Resultado)
            if slider_rel_x < vw:
                clip_r = max(0, slider_rel_x)
                combined.paste(after_view.crop((clip_r, 0, vw, vh)), (clip_r, 0))
            
            # 6. Mostrar en Canvas
            self.viewer_photo = ImageTk.PhotoImage(combined)
            self.canvas_viewer.delete("all")
            self.canvas_viewer.create_image(vx1, vy1, anchor=tk.NW, image=self.viewer_photo)
            
            # Dibujar línea del slider si es visible
            if vx1 <= slider_canvas_x <= vx2:
                self.canvas_viewer.create_line(slider_canvas_x, vy1, slider_canvas_x, vy2, fill="white", width=2)
                self.canvas_viewer.create_oval(slider_canvas_x-10, vy1 + vh//2 - 10, slider_canvas_x+10, vy1 + vh//2 + 10, fill="white", outline="gray")
                
        except Exception as e:
            print(f"Error en visor Viewport: {e}")
            import traceback
            traceback.print_exc()


    def on_viewer_scroll(self, event):
        """Maneja el zoom de forma optimizada"""
        old_zoom = self.viewer_zoom
        
        if event.num == 4 or (hasattr(event, 'delta') and event.delta > 0): # Zoom In
            self.viewer_zoom *= 1.2
        else: # Zoom Out
            self.viewer_zoom /= 1.2
            
        self.viewer_zoom = max(0.1, min(self.viewer_zoom, 100.0))
        
        # Ajustar offset para que el zoom sea hacia el centro del puntero (opcional, por ahora simple)
        self.refresh_viewer()

    def on_viewer_click(self, event):
        # Detectar si clickea cerca del slider
        cw = self.canvas_viewer.winfo_width()
        # Usar imageBase de los temporales
        base_img = self.viewer_img_right if self.viewer_img_right else self.viewer_img_left
        if not base_img: return
        
        img_w, img_h = base_img.size
        fit_scale = min(cw / img_w, self.canvas_viewer.winfo_height() / img_h) * 0.9
        current_scale = fit_scale * self.viewer_zoom
        rw = int(img_w * current_scale)
        rx = (cw - rw) // 2 + self.viewer_offset_x
        
        slider_x = rx + int(rw * self.viewer_slider_ratio)
        
        if abs(event.x - slider_x) < 20:
            self.is_dragging_slider = True
            self.is_interacting = True # Optimización: Comienza interacción (baja calidad)
        else:
            # Si no es el slider, iniciamos PAN con botón izquierdo también
            self.is_panning = True
            self.is_interacting = True
        
        self.viewer_last_mouse_x = event.x
        self.viewer_last_mouse_y = event.y

    def on_viewer_release(self, event):
        self.is_dragging_slider = False
        self.is_panning = False
        self.is_interacting = False # Optimización: Fin interacción
        self.refresh_viewer() # Redibujar con alta calidad

    def on_viewer_motion(self, event):
        if self.is_dragging_slider:
            cw = self.canvas_viewer.winfo_width()
            base_img = self.viewer_img_right if self.viewer_img_right else self.viewer_img_left
            if not base_img: return
            
            img_w, img_h = base_img.size
            fit_scale = min(cw / img_w, self.canvas_viewer.winfo_height() / img_h) * 0.9
            current_scale = fit_scale * self.viewer_zoom
            rw = int(img_w * current_scale)
            rx = (cw - rw) // 2 + self.viewer_offset_x
            
            # Calcular nueva ratio
            if rw > 0:
                new_ratio = (event.x - rx) / rw
                self.viewer_slider_ratio = max(0.0, min(new_ratio, 1.0))
                self.refresh_viewer()
        elif self.is_panning:
            # Lógica de pan integrada en motion si es botón izquierdo
            dx = event.x - self.viewer_last_mouse_x
            dy = event.y - self.viewer_last_mouse_y
            self.viewer_offset_x += dx
            self.viewer_offset_y += dy
            self.viewer_last_mouse_x = event.x
            self.viewer_last_mouse_y = event.y
            self.refresh_viewer()

    def start_pan(self, event):
        self.is_panning = True
        self.is_interacting = True # Optimización: Inicio pan
        self.viewer_last_mouse_x = event.x
        self.viewer_last_mouse_y = event.y

    def do_pan(self, event):
        if self.is_panning:
            dx = event.x - self.viewer_last_mouse_x
            dy = event.y - self.viewer_last_mouse_y
            self.viewer_offset_x += dx
            self.viewer_offset_y += dy
            self.viewer_last_mouse_x = event.x
            self.viewer_last_mouse_y = event.y
            self.refresh_viewer()

    def stop_pan(self, event):
        self.is_panning = False
        self.is_interacting = False # Optimización: Fin pan
        self.refresh_viewer() # Redibujar con alta calidad
    
    def display_image(self, canvas, img, img_type):
        """Muestra una IMG en el canvas especificado"""
        if img is None:
            return
        
        canvas.update()
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 320
            canvas_height = 600
        
        # Redimensionar para visualización manteniendo aspecto
        display_img = self.resize_maintain_aspect(img, canvas_width - 10, canvas_height - 10)
        
        # Convertir para mostrar
        photo = ImageTk.PhotoImage(display_img)
        
        # Guardar referencia
        if img_type == 'original':
            self.photo_original = photo
        elif img_type == 'mask':
            self.photo_mask = photo
        elif img_type == 'target':
            self.photo_target = photo
        elif img_type == 'result':
            self.photo_result = photo
        
        # Limpiar y mostrar
        canvas.delete("all")
        x = (canvas_width - display_img.width) // 2
        y = (canvas_height - display_img.height) // 2
        canvas.create_image(x, y, anchor=tk.NW, image=photo)
    
    def resize_maintain_aspect(self, img, max_width, max_height):
        """Redimensiona IMG manteniendo proporción"""
        width, height = img.size
        aspect = width / height
        
        if width > max_width or height > max_height:
            if aspect > 1:
                new_width = max_width
                new_height = int(max_width / aspect)
            else:
                new_height = max_height
                new_width = int(max_height * aspect)
            
            return img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        return img
    
    def save_mask(self):
        """Guarda la máscara generada"""
        if self.mask_img is None:
            messagebox.showwarning("Advertencia", "Primero debes cargar una IMG.")
            return
        
        
        default_name = f"{self.original_filename}.png" if hasattr(self, 'original_filename') else "mask.png"
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("Todos", "*.*")]
        )
        
        if file_path:
            try:
                self.mask_img.save(file_path, quality=100, optimize=False)
                messagebox.showinfo("Éxito", "Máscara guardada correctamente.")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo guardar la máscara:\n{str(e)}")
    
    def save_result(self):
        """Guarda la IMG resultado con transparencia aplicada"""
        if self.result_img is None:
            messagebox.showwarning("Advertencia", "Primero debes aplicar la máscara.")
            return
        
        default_name = f"{self.original_filename}.png" if hasattr(self, 'original_filename') else "result.png"
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG (recomendado)", "*.png"), ("WebP", "*.webp")]
        )
        
        if file_path:
            try:
                # Guardar con máxima calidad
                if file_path.lower().endswith('.png'):
                    self.result_img.save(file_path, format='PNG', compress_level=0)
                elif file_path.lower().endswith('.webp'):
                    self.result_img.save(file_path, format='WEBP', quality=100, method=6)
                else:
                    self.result_img.save(file_path, quality=100)
                
                messagebox.showinfo("Éxito", 
                    f"IMG guardada correctamente.\nResolución: {self.result_img.width}x{self.result_img.height}")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo guardar la IMG:\n{str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = MaskGenerator(root)
    root.mainloop()
