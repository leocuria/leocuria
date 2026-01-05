import cv2
import numpy as np
import base64
import io
import matplotlib.pyplot as plt
from google.colab import output
from IPython.display import display, Javascript, HTML
from base64 import b64decode
import io as iolib

# Instalación de librerías
# !pip install -q reportlab
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.units import inch
from reportlab.lib import colors


class HairAnalyzer:
    """
    Analizador de cabello mejorado que se enfoca específicamente en la textura
    y características del cabello, excluyendo otros bordes como piel, cejas, etc.
    """

    def __init__(self):
        # Parámetros para detección de piel (espacio YCrCb)
        self.skin_lower = np.array([0, 133, 77], dtype=np.uint8)
        self.skin_upper = np.array([255, 173, 127], dtype=np.uint8)

        # Filtros Gabor para análisis de textura direccional
        self.gabor_kernels = self._create_gabor_kernels()

    def _create_gabor_kernels(self):
        """Crea banco de filtros Gabor para detectar texturas direccionales del cabello."""
        kernels = []
        ksize = 21
        sigma = 4.0
        lambd = 10.0
        gamma = 0.5
        psi = 0

        # Múltiples orientaciones para capturar diferentes direcciones de cabello
        for theta in np.arange(0, np.pi, np.pi / 8):
            kernel = cv2.getGaborKernel(
                (ksize, ksize), sigma, theta, lambd, gamma, psi, ktype=cv2.CV_32F
            )
            kernel /= 1.5 * kernel.sum()
            kernels.append(kernel)
        return kernels

    def _detect_skin_mask(self, img):
        """Detecta regiones de piel para excluirlas del análisis de cabello."""
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(ycrcb, self.skin_lower, self.skin_upper)

        # Operaciones morfológicas para limpiar la máscara
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)

        return skin_mask

    def _detect_hair_region(self, img, skin_mask):
        """
        Detecta la región del cabello basándose en:
        1. Parte superior de la imagen (donde típicamente está el cabello)
        2. Exclusión de regiones de piel
        3. Color oscuro característico del cabello
        """
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # ROI ampliada: parte superior de la imagen donde está el cabello
        # Desde el tope hasta ~35% de la altura (cubre cabello largo también)
        hair_roi_top = int(h * 0.0)
        hair_roi_bottom = int(h * 0.35)
        hair_roi_left = int(w * 0.15)
        hair_roi_right = int(w * 0.85)

        # Crear máscara de región de interés
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        roi_mask[hair_roi_top:hair_roi_bottom, hair_roi_left:hair_roi_right] = 255

        # Excluir piel de la ROI
        hair_mask = cv2.bitwise_and(roi_mask, cv2.bitwise_not(skin_mask))

        # También considerar regiones laterales (cabello a los lados)
        side_roi_top = int(h * 0.15)
        side_roi_bottom = int(h * 0.50)
        # Lado izquierdo
        roi_mask[side_roi_top:side_roi_bottom, 0:int(w * 0.20)] = 255
        # Lado derecho
        roi_mask[side_roi_top:side_roi_bottom, int(w * 0.80):w] = 255

        # Máscara final de cabello
        hair_mask = cv2.bitwise_and(roi_mask, cv2.bitwise_not(skin_mask))

        # Filtrar por luminosidad (cabello típicamente más oscuro que la piel)
        # Pero también considerar cabello rubio/claro
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Detección de cabello oscuro
        dark_hair = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 100]))

        # Detección de cabello con saturación (rubio, castaño, pelirrojo)
        colored_hair = cv2.inRange(hsv, np.array([0, 20, 20]), np.array([30, 255, 200]))

        # Combinar detecciones de color
        hair_color_mask = cv2.bitwise_or(dark_hair, colored_hair)

        # Aplicar máscara de color solo si hay suficiente detección
        if np.sum(hair_color_mask > 0) > (h * w * 0.01):
            hair_mask = cv2.bitwise_and(hair_mask, hair_color_mask)

        return hair_mask, gray

    def _apply_gabor_filters(self, gray, mask):
        """Aplica filtros Gabor para analizar la textura direccional del cabello."""
        filtered_images = []

        for kernel in self.gabor_kernels:
            filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
            # Aplicar máscara
            filtered_masked = cv2.bitwise_and(
                filtered.astype(np.uint8),
                filtered.astype(np.uint8),
                mask=mask
            )
            filtered_images.append(filtered_masked)

        return filtered_images

    def _analyze_texture_metrics(self, gray, hair_mask):
        """
        Calcula métricas de textura específicas para clasificación de cabello.
        """
        # Aplicar máscara al área de análisis
        hair_region = cv2.bitwise_and(gray, gray, mask=hair_mask)

        # Contar píxeles válidos
        valid_pixels = np.sum(hair_mask > 0)
        if valid_pixels < 100:
            return None  # No hay suficiente cabello detectado

        # 1. ANÁLISIS DE BORDES ESPECÍFICOS DE CABELLO
        # Usar Canny con parámetros ajustados para texturas finas
        blurred = cv2.GaussianBlur(hair_region, (3, 3), 0)
        edges = cv2.Canny(blurred, 30, 90)
        edges_masked = cv2.bitwise_and(edges, edges, mask=hair_mask)
        edge_density = np.sum(edges_masked > 0) / valid_pixels

        # 2. ANÁLISIS DE TEXTURA CON GABOR
        gabor_responses = self._apply_gabor_filters(gray, hair_mask)

        # Calcular energía de Gabor (indicador de textura direccional)
        gabor_energies = [np.mean(np.abs(resp[hair_mask > 0])) for resp in gabor_responses]
        max_gabor_energy = max(gabor_energies) if gabor_energies else 0
        gabor_variance = np.var(gabor_energies) if gabor_energies else 0

        # 3. ANÁLISIS DE VARIANZA LOCAL (textura)
        # Ventana pequeña para detectar variaciones finas del cabello
        kernel_size = 5
        local_mean = cv2.blur(hair_region.astype(float), (kernel_size, kernel_size))
        local_sq_mean = cv2.blur((hair_region.astype(float))**2, (kernel_size, kernel_size))
        local_variance = local_sq_mean - local_mean**2
        local_variance_masked = local_variance[hair_mask > 0]
        mean_local_variance = np.mean(local_variance_masked) if len(local_variance_masked) > 0 else 0

        # 4. ANÁLISIS DE DIRECCIONALIDAD
        # Calcular gradientes
        sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)

        # Orientación de gradientes
        angles = np.arctan2(sobely, sobelx)
        angles_masked = angles[hair_mask > 0]

        # Histograma de direcciones (cabello tiene direcciones más consistentes)
        if len(angles_masked) > 0:
            hist, _ = np.histogram(angles_masked, bins=18, range=(-np.pi, np.pi))
            hist = hist / hist.sum() if hist.sum() > 0 else hist
            direction_entropy = -np.sum(hist * np.log(hist + 1e-10))
            dominant_direction_strength = np.max(hist)
        else:
            direction_entropy = 0
            dominant_direction_strength = 0

        # 5. ANÁLISIS DE FRECUENCIA (FFT)
        # El cabello tiene patrones de alta frecuencia característicos
        if valid_pixels > 500:
            # Extraer región cuadrada para FFT
            coords = np.where(hair_mask > 0)
            if len(coords[0]) > 0:
                y_min, y_max = coords[0].min(), coords[0].max()
                x_min, x_max = coords[1].min(), coords[1].max()

                hair_patch = gray[y_min:y_max, x_min:x_max]
                if hair_patch.size > 100:
                    # Redimensionar a tamaño fijo para FFT
                    hair_patch_resized = cv2.resize(hair_patch, (64, 64))
                    fft = np.fft.fft2(hair_patch_resized)
                    fft_shift = np.fft.fftshift(fft)
                    magnitude = np.abs(fft_shift)

                    # Ratio de alta vs baja frecuencia
                    center = magnitude.shape[0] // 2
                    low_freq = magnitude[center-8:center+8, center-8:center+8].mean()
                    high_freq = magnitude.mean()
                    freq_ratio = high_freq / (low_freq + 1e-10)
                else:
                    freq_ratio = 1.0
            else:
                freq_ratio = 1.0
        else:
            freq_ratio = 1.0

        return {
            'edge_density': edge_density,
            'gabor_energy': max_gabor_energy,
            'gabor_variance': gabor_variance,
            'local_variance': mean_local_variance,
            'direction_entropy': direction_entropy,
            'direction_strength': dominant_direction_strength,
            'freq_ratio': freq_ratio,
            'valid_pixels': valid_pixels
        }

    def classify_hair(self, img):
        """
        Clasificación mejorada de tipo de cabello usando múltiples métricas.

        Retorna: (tipo, descripción, rutina_recomendada)
        """
        h, w = img.shape[:2]

        # Detectar piel para exclusión
        skin_mask = self._detect_skin_mask(img)

        # Detectar región de cabello
        hair_mask, gray = self._detect_hair_region(img, skin_mask)

        # Analizar métricas de textura
        metrics = self._analyze_texture_metrics(gray, hair_mask)

        if metrics is None or metrics['valid_pixels'] < 500:
            # Muy poco cabello detectado
            return (
                "Escaso / Rapado",
                "Baja densidad folicular detectada. Cuero cabelludo visible o cabello muy corto.",
                [
                    ["Lavado", "Shampoo pH Neutro suave"],
                    ["Cuidado", "Protección solar capilar SPF"],
                    ["Tratamiento", "Sérum estimulante con biotina"]
                ],
                metrics
            )

        # Extraer métricas clave
        edge_density = metrics['edge_density']
        gabor_energy = metrics['gabor_energy']
        local_variance = metrics['local_variance']
        direction_entropy = metrics['direction_entropy']
        direction_strength = metrics['direction_strength']
        freq_ratio = metrics['freq_ratio']

        # Normalizar área de cabello detectada
        total_area = h * w
        hair_coverage = metrics['valid_pixels'] / total_area

        # CLASIFICACIÓN MULTI-CRITERIO

        # Score de textura (mayor = más textura/rizos)
        texture_score = (
            edge_density * 100 +           # Bordes detectados
            local_variance / 100 +          # Variación local
            gabor_energy * 2 +              # Respuesta Gabor
            freq_ratio * 0.5                # Componente frecuencial
        )

        # Score de direccionalidad (menor entropía = más direccional/liso)
        directionality_score = direction_strength * 10 - direction_entropy

        # CLASIFICACIÓN FINAL
        if hair_coverage < 0.02:
            # Cobertura muy baja
            h_type = "Escaso / Rapado"
            h_desc = "Baja densidad folicular. Cuero cabelludo visible o cabello muy corto."
            h_rutina = [
                ["Lavado", "Shampoo pH Neutro suave"],
                ["Cuidado", "Protección solar capilar SPF"],
                ["Tratamiento", "Sérum estimulante con biotina"]
            ]

        elif texture_score < 1.5 and directionality_score > 0.3:
            # Baja textura + alta direccionalidad = Liso
            if hair_coverage < 0.08:
                h_type = "Liso Corto"
                h_desc = "Hebra lacia corta con textura uniforme y dirección definida."
                h_rutina = [
                    ["Lavado", "Shampoo de volumen sin sulfatos"],
                    ["Cuidado", "Tónico capilar ligero"],
                    ["Styling", "Mousse de volumen y secado con aire frío"]
                ]
            else:
                h_type = "Liso Largo"
                h_desc = "Hebra lacia con caída natural, superficie uniforme y brillo."
                h_rutina = [
                    ["Lavado", "Shampoo clarificante semanal"],
                    ["Cuidado", "Acondicionador en puntas únicamente"],
                    ["Tratamiento", "Sérum anti-frizz con silicona ligera"]
                ]

        elif texture_score < 3.0:
            # Textura media = Ondulado
            if direction_entropy > 1.5:
                h_type = "Ondulado Definido (Tipo 2B-2C)"
                h_desc = "Ondas marcadas con patrón 'S' definido. Tendencia al frizz."
                h_rutina = [
                    ["Lavado", "Shampoo hidratante sin sulfatos"],
                    ["Cuidado", "Mascarilla semanal con keratina"],
                    ["Styling", "Crema de peinar y difusor a baja temperatura"]
                ]
            else:
                h_type = "Ondulado Suave (Tipo 2A)"
                h_desc = "Ondas sutiles cerca de las puntas. Raíz más lisa."
                h_rutina = [
                    ["Lavado", "Shampoo equilibrante"],
                    ["Cuidado", "Leave-in ligero"],
                    ["Styling", "Mousse definidor de ondas"]
                ]

        elif texture_score < 5.0:
            # Alta textura = Rizado
            h_type = "Rizado (Tipo 3A-3B)"
            h_desc = "Rizos definidos en espiral. Alta textura y volumen natural."
            h_rutina = [
                ["Lavado", "Co-wash o shampoo ultra-hidratante"],
                ["Cuidado", "Deep conditioning semanal"],
                ["Styling", "Gel o crema de rizos, técnica 'plopping'"]
            ]

        else:
            # Muy alta textura = Afro/Coily
            h_type = "Afro / Coily (Tipo 4A-4C)"
            h_desc = "Rizos muy apretados o patrón zigzag. Máxima textura y encogimiento."
            h_rutina = [
                ["Lavado", "Co-wash con acondicionador rico"],
                ["Cuidado", "LOC method (Liquid-Oil-Cream)"],
                ["Tratamiento", "Aceites naturales (argán, jojoba, coco)"],
                ["Protección", "Satén/seda para dormir"]
            ]

        return (h_type, h_desc, h_rutina, metrics)


def run_beauty_ai_improved():
    """Versión mejorada con análisis de cabello optimizado."""
    output.clear()
    plt.ioff()

    # --- INTERFAZ MEDIAPIPE CON MARCO OVALADO Y BOTÓN DINÁMICO ---
    js = Javascript('''
        async function startSystem() {
            const scripts = [
                'https://cdn.jsdelivr.net/npm/@mediapipe/face_detection',
                'https://cdn.jsdelivr.net/npm/@mediapipe/camera_utils'
            ];
            for (const src of scripts) {
                const script = document.createElement('script');
                script.src = src;
                document.head.appendChild(script);
                await new Promise(resolve => script.onload = resolve);
            }

            if (document.getElementById('beauty-node')) document.getElementById('beauty-node').remove();
            const div = document.createElement('div');
            div.id = 'beauty-node';
            div.style.cssText = 'text-align:center; padding:40px; background:#000; border-radius:30px; color:#fff; font-family:sans-serif;';

            const container = document.createElement('div');
            container.style.position = 'relative'; container.style.display = 'inline-block';

            const video = document.createElement('video');
            video.style.cssText = 'width:600px; border-radius:20px; transform:scaleX(-1); border:1px solid #333;';

            // a) MARCO OVALADO
            const tutor = document.createElement('div');
            tutor.id = 'tutor-box';
            tutor.style.cssText = 'position:absolute; top:19%; left:37%; width:32%; height:60%; border:4px solid #ff4757; border-radius:50%; box-shadow:0 0 20px #ff4757; pointer-events:none; transition: all 0.3s; z-index:10;';

            const btn = document.createElement('button');
            btn.textContent = 'BUSCANDO ROSTRO...';
            btn.disabled = true;
            btn.style.cssText = 'margin-top:25px; padding:18px 60px; border-radius:50px; background:#ff4757; color:#fff; font-weight:bold; border:none; cursor:not-allowed; transition: 0.4s; font-size:16px; letter-spacing:1px;';

            div.appendChild(container); container.appendChild(video); container.appendChild(tutor);
            div.appendChild(btn);
            document.querySelector('#output-area').appendChild(div);

            const faceDetection = new FaceDetection({
                locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_detection/${file}`
            });
            faceDetection.setOptions({ model: 'short', minDetectionConfidence: 0.6 });

            faceDetection.onResults((results) => {
                if (results.detections.length > 0) {
                    const det = results.detections[0];
                    const box = det.boundingBox;
                    const kp = det.landmarks;

                    // Validación Flexible: Centrado, Nivelación y Tamaño
                    const isCentered = box.xCenter > 0.35 && box.xCenter < 0.65;
                    const isLeveled = Math.abs(kp[0].y - kp[1].y) < 0.05;
                    const isCorrectSize = box.width > 0.20;

                    if (isCentered && isLeveled && isCorrectSize) {
                        tutor.style.borderColor = '#2ed573';
                        tutor.style.boxShadow = '0 0 35px #2ed573';
                        btn.style.background = '#2ed573';
                        btn.textContent = 'EJECUTAR ANÁLISIS COMPLETO';
                        btn.disabled = false;
                        btn.style.cursor = 'pointer';
                    } else {
                        tutor.style.borderColor = '#ffa502';
                        btn.style.background = '#ffa502';
                        btn.textContent = 'AJUSTE SU POSICIÓN';
                        btn.disabled = true;
                    }
                } else {
                    tutor.style.borderColor = '#ff4757';
                    btn.style.background = '#ff4757';
                    btn.textContent = 'ROSTRO NO DETECTADO';
                    btn.disabled = true;
                }
            });

            const camera = new Camera(video, {
                onFrame: async () => { await faceDetection.send({image: video}); },
                width: 640, height: 480
            });
            camera.start();

            return new Promise((resolve) => {
                btn.onclick = () => {
                    const canvas = document.createElement('canvas');
                    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
                    const ctx = canvas.getContext('2d');
                    ctx.translate(canvas.width, 0); ctx.scale(-1, 1);
                    ctx.drawImage(video, 0, 0);
                    camera.stop(); div.remove();
                    resolve(canvas.toDataURL('image/jpeg', 0.98));
                };
            });
        }
        startSystem();
    ''')
    display(js)

    try:
        data_url = output.eval_js('startSystem()')
        img_bytes = b64decode(data_url.split(",")[1])
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), 1)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # --- ANÁLISIS DE PIEL (ORIGINAL) ---
        skin_roi = gray[int(h*0.45):int(h*0.55), int(w*0.45):int(w*0.55)]
        brightness = np.median(skin_roi)
        std_skin = np.std(skin_roi)
        s_label = "Tipo II" if brightness > 175 else ("Tipo III" if brightness > 125 else "Tipo IV/V")
        spf = "50+ Amplio Espectro" if brightness > 175 else "30-50 Dry Touch"

        if std_skin > 18:
            s_type, s_desc = "Grasa", "Exceso de sebo y poros dilatados detectados."
            s_evitar = "Aceites pesados y productos comedogénicos."
            s_rutina = [["Limpieza", "Gel Salicílico"], ["Tratamiento", "Sérum Niacinamida"], ["Hidratación", "Gel Oil-Free"]]
        elif std_skin < 11:
            s_type, s_desc = "Seca / Sensible", "Falta de lípidos y tendencia a la tirantez."
            s_evitar = "Alcoholes secantes y agua muy caliente."
            s_rutina = [["Limpieza", "Limpiador en crema"], ["Tratamiento", "Ácido Hialurónico"], ["Hidratación", "Crema reparadora"]]
        else:
            s_type, s_desc = "Mixta", "Zona T grasa y mejillas normales."
            s_evitar = "Astringentes fuertes en zonas secas."
            s_rutina = [["Limpieza", "Limpiador suave"], ["Tratamiento", "Sérum equilibrante"], ["Hidratación", "Loción ligera"]]

        # --- ANÁLISIS DE CABELLO MEJORADO ---
        hair_analyzer = HairAnalyzer()
        h_type, h_desc, h_rutina, hair_metrics = hair_analyzer.classify_hair(img)

        # Gráfico Fototipo
        score = 2 if s_label == "Tipo II" else (3 if s_label == "Tipo III" else 5)
        fig, ax = plt.subplots(figsize=(5, 0.6))
        ax.barh([''], [6], color='#eeeeee')
        ax.barh([''], [score], color='#6c5ce7')
        ax.set_xlim(0, 6); ax.axis('off')
        buf_graph = iolib.BytesIO(); plt.savefig(buf_graph, format='png', bbox_inches='tight', transparent=True); plt.close(fig)
        graph_b64 = base64.b64encode(buf_graph.getvalue()).decode('utf-8')

        # Métricas de cabello para debug/visualización (opcional)
        metrics_html = ""
        if hair_metrics:
            metrics_html = f"""
            <div style="background:#f0f0f0; padding:10px; border-radius:8px; margin-top:10px; font-size:11px;">
                <b>Métricas de análisis:</b><br>
                Densidad bordes: {hair_metrics['edge_density']:.4f} |
                Energía Gabor: {hair_metrics['gabor_energy']:.2f} |
                Varianza local: {hair_metrics['local_variance']:.2f}<br>
                Entropía dirección: {hair_metrics['direction_entropy']:.2f} |
                Píxeles analizados: {hair_metrics['valid_pixels']}
            </div>
            """

        # --- REPORTE HTML ---
        output.clear()
        html_report = f"""
        <div style="font-family:sans-serif; max-width:900px; margin:auto; background:#fff; border-radius:30px; box-shadow:0 20px 60px rgba(0,0,0,0.1); overflow:hidden;">
            <div style="background:#1a1a1a; padding:50px; text-align:center;">
                <h1 style="margin:0; color:#ffffff; letter-spacing:4px;">Beauty & Hair Analysis - AI</h1>
                <p style="color:rgba(255,255,255,0.6); margin-top:10px;">DIAGNÓSTICO BIOMÉTRICO PROFESIONAL v2.0</p>
            </div>
            <div style="padding:40px;">
                <div style="display:flex; gap:30px; margin-bottom:40px; border-bottom:1px solid #eee; padding-bottom:30px;">
                    <img src="{data_url}" style="width:280px; border-radius:20px; border:6px solid #f8f9fa;">
                    <div style="flex:1;">
                        <h3 style="color:#6c5ce7; margin-top:0;">FOTOTIPO: {s_label}</h3>
                        <img src="data:image/png;base64,{graph_b64}" style="width:100%; margin:15px 0;">
                        <div style="background:#f8f9ff; padding:15px; border-radius:12px; border:1px solid #e0e0ff;">
                            <b>Protección Sugerida:</b> {spf}
                        </div>
                    </div>
                </div>
                <h2 style="color:#2d3436; border-left:6px solid #6c5ce7; padding-left:15px;">PIEL: {s_type}</h2>
                <p style="padding-left:15px;"><b>Descripción:</b> {s_desc}</p>
                <p style="padding-left:15px; color:#d63031;"><b>Evitar:</b> {s_evitar}</p>
                <table style="width:100%; border-collapse:collapse; margin:20px 0;">
                    <tr style="background:#f8f9fa;"><th style="padding:12px; text-align:left;">Paso</th><th style="padding:12px; text-align:left;">Acción</th></tr>
                    {" ".join([f"<tr><td style='padding:10px; border-bottom:1px solid #eee;'><b>{p[0]}</b></td><td style='padding:10px; border-bottom:1px solid #eee;'>{p[1]}</td></tr>" for p in s_rutina])}
                </table>
                <h2 style="color:#2d3436; border-left:6px solid #a29bfe; padding-left:15px; margin-top:40px;">CABELLO: {h_type}</h2>
                <p style="padding-left:15px;"><b>Estado:</b> {h_desc}</p>
                {metrics_html}
                <table style="width:100%; border-collapse:collapse; margin:20px 0;">
                    <tr style="background:#f8f9fa;"><th style="padding:12px; text-align:left;">Paso</th><th style="padding:12px; text-align:left;">Acción</th></tr>
                    {" ".join([f"<tr><td style='padding:10px; border-bottom:1px solid #eee;'><b>{p[0]}</b></td><td style='padding:10px; border-bottom:1px solid #eee;'>{p[1]}</td></tr>" for p in h_rutina])}
                </table>
            </div>
        </div>
        """
        display(HTML(html_report))

        # --- PDF COMPLETO ---
        pdf_name = "Analisis_Biometrico_Profesional.pdf"
        doc = SimpleDocTemplate(pdf_name, pagesize=letter, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40)
        styles = getSampleStyleSheet()

        styles.add(ParagraphStyle(name='HeaderPDF', alignment=TA_CENTER, fontSize=22, textColor=colors.white, backColor=colors.black, borderPadding=15, spaceAfter=20))
        styles.add(ParagraphStyle(name='SkinTitlePDF', fontSize=16, textColor=colors.HexColor('#2d3436'), borderLeftWidth=6, borderLeftColor=colors.HexColor('#6c5ce7'), leftIndent=12, spaceBefore=20, spaceAfter=10))
        styles.add(ParagraphStyle(name='HairTitlePDF', fontSize=16, textColor=colors.HexColor('#2d3436'), borderLeftWidth=6, borderLeftColor=colors.HexColor('#a29bfe'), leftIndent=12, spaceBefore=20, spaceAfter=10))
        styles.add(ParagraphStyle(name='NormalIndent', fontSize=10, leftIndent=12, spaceAfter=5))
        styles.add(ParagraphStyle(name='AvoidText', fontSize=10, textColor=colors.HexColor('#d63031'), leftIndent=12))

        story = [Paragraph("Beauty & Hair Analysis - AI", styles['HeaderPDF']), Paragraph("<font color='grey' size='9'>DIAGNÓSTICO BIOMÉTRICO PROFESIONAL v2.0</font>", styles['HeaderPDF']), Spacer(1, 10)]

        buf_img = iolib.BytesIO(img_bytes)
        buf_graph.seek(0)
        col_info = [
            Paragraph(f"<font color='#6c5ce7' size='14'><b>FOTOTIPO: {s_label}</b></font>", styles['Normal']),
            Spacer(1, 10),
            RLImage(buf_graph, width=3*inch, height=0.4*inch),
            Spacer(1, 10),
            Paragraph(f"<b>Protección Sugerida:</b> {spf}", styles['Normal'])
        ]
        story.append(Table([[RLImage(buf_img, width=2.4*inch, height=2.2*inch), col_info]], colWidths=[2.8*inch, 3.2*inch]))

        story.append(Paragraph(f"PIEL: {s_type}", styles['SkinTitlePDF']))
        story.append(Paragraph(f"<b>Descripción:</b> {s_desc}", styles['NormalIndent']))
        story.append(Paragraph(f"<b>Evitar:</b> {s_evitar}", styles['AvoidText']))
        t_skin = Table([["Paso", "Acción"]] + s_rutina, colWidths=[1.5*inch, 4.5*inch])
        t_skin.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#f8f9fa')), ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#eeeeee')), ('PADDING',(0,0),(-1,-1),8), ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold')]))
        story.append(t_skin)

        story.append(Paragraph(f"CABELLO: {h_type}", styles['HairTitlePDF']))
        story.append(Paragraph(f"<b>Estado:</b> {h_desc}", styles['NormalIndent']))
        t_hair = Table([["Paso", "Acción"]] + h_rutina, colWidths=[1.5*inch, 4.5*inch])
        t_hair.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#f8f9fa')), ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#eeeeee')), ('PADDING',(0,0),(-1,-1),8), ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold')]))
        story.append(t_hair)

        doc.build(story)
        display(Javascript(f'google.colab.files.download("{pdf_name}")'))

    except Exception as e:
        print(f"Error en el sistema: {e}")
        import traceback
        traceback.print_exc()


# Ejecutar la versión mejorada
run_beauty_ai_improved()
