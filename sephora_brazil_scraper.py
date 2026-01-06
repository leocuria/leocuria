"""
Sephora Brazil Scraper - Skin Care Products and Reviews
========================================================

Este script permite extraer productos de Skin Care y sus reviews de Sephora Brazil.
El formato de salida es compatible con el dataset de Kaggle:
https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews

Autor: Leocuria
Fecha: 2024

Requisitos:
    pip install requests beautifulsoup4 pandas selenium webdriver-manager tqdm
"""

import os
import re
import json
import time
import random
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from urllib.parse import urljoin, urlparse, parse_qs

import requests
from bs4 import BeautifulSoup
import pandas as pd
from tqdm import tqdm

# Selenium imports (para contenido renderizado con JavaScript)
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from webdriver_manager.chrome import ChromeDriverManager
    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False
    print("Selenium no instalado. Instale con: pip install selenium webdriver-manager")

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('sephora_scraper.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES - Estructura de datos compatible con Kaggle
# =============================================================================

@dataclass
class Product:
    """Estructura de producto compatible con el dataset de Kaggle."""
    product_id: str = ""
    product_name: str = ""
    brand_id: str = ""
    brand_name: str = ""
    loves_count: int = 0
    rating: float = 0.0
    reviews: int = 0
    size: str = ""
    variation_type: str = ""
    variation_value: str = ""
    variation_desc: str = ""
    ingredients: str = ""
    price_usd: float = 0.0
    value_price_usd: float = 0.0
    sale_price_usd: float = 0.0
    limited_edition: bool = False
    new: bool = False
    online_only: bool = False
    out_of_stock: bool = False
    sephora_exclusive: bool = False
    highlights: str = ""
    primary_category: str = "Skincare"
    secondary_category: str = ""
    tertiary_category: str = ""
    child_count: int = 0
    child_max_price: float = 0.0
    child_min_price: float = 0.0
    product_url: str = ""
    image_url: str = ""


@dataclass
class Review:
    """Estructura de review compatible con el dataset de Kaggle."""
    author_id: str = ""
    rating: int = 0
    is_recommended: bool = True
    helpfulness: float = 0.0
    total_feedback_count: int = 0
    total_neg_feedback_count: int = 0
    total_pos_feedback_count: int = 0
    submission_time: str = ""
    review_text: str = ""
    review_title: str = ""
    skin_tone: str = ""
    eye_color: str = ""
    skin_type: str = ""
    hair_color: str = ""
    product_id: str = ""
    product_name: str = ""
    brand_name: str = ""


# =============================================================================
# CONFIGURACIÓN
# =============================================================================

class Config:
    """Configuración del scraper."""

    # URLs base de Sephora Brazil
    BASE_URL = "https://www.sephora.com.br"

    # Categorías de Skin Care
    SKINCARE_CATEGORIES = {
        "cuidados-rosto": "Cuidados com o Rosto",
        "limpeza-facial": "Limpeza Facial",
        "hidratantes": "Hidratantes",
        "tratamentos": "Tratamentos",
        "olhos-labios": "Olhos e Lábios",
        "mascaras-faciais": "Máscaras Faciais",
        "protetores-solares": "Protetores Solares",
        "anti-idade": "Anti-Idade",
        "acne": "Acne",
        "esfoliantes": "Esfoliantes",
    }

    # API de reviews (BazaarVoice)
    BAZAARVOICE_API = "https://api.bazaarvoice.com/data/reviews.json"
    BAZAARVOICE_PASSKEY = "caYgyVsPvLNLOuMS4Ze4lA8D6n1D93B4AEVL0AURAH6dg"  # Clave pública

    # Headers para requests
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }

    # Configuración de scraping
    REQUEST_TIMEOUT = 30
    RETRY_ATTEMPTS = 3
    DELAY_BETWEEN_REQUESTS = (1, 3)  # segundos (min, max)
    REVIEWS_PER_PAGE = 100
    MAX_REVIEWS_PER_PRODUCT = 500

    # Directorio de salida
    OUTPUT_DIR = "sephora_data"


# =============================================================================
# SCRAPER PRINCIPAL
# =============================================================================

class SephoraBrazilScraper:
    """
    Scraper para extraer productos y reviews de Sephora Brazil.

    Uso:
        scraper = SephoraBrazilScraper()
        scraper.run()
    """

    def __init__(self, use_selenium: bool = True):
        """
        Inicializa el scraper.

        Args:
            use_selenium: Usar Selenium para contenido JS (recomendado)
        """
        self.config = Config()
        self.session = requests.Session()
        self.session.headers.update(self.config.HEADERS)

        self.use_selenium = use_selenium and SELENIUM_AVAILABLE
        self.driver = None

        self.products: List[Product] = []
        self.reviews: List[Review] = []

        # Crear directorio de salida
        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)

        logger.info("Scraper inicializado")

    def _init_selenium(self) -> webdriver.Chrome:
        """Inicializa el driver de Selenium."""
        options = Options()
        options.add_argument("--headless")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument(f"user-agent={self.config.HEADERS['User-Agent']}")
        options.add_argument("--window-size=1920,1080")
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])

        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=options)
        driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
            "source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
        })

        return driver

    def _random_delay(self):
        """Aplica un delay aleatorio entre requests."""
        delay = random.uniform(*self.config.DELAY_BETWEEN_REQUESTS)
        time.sleep(delay)

    def _make_request(self, url: str, method: str = "GET", **kwargs) -> Optional[requests.Response]:
        """
        Realiza una request con reintentos.

        Args:
            url: URL a solicitar
            method: Método HTTP
            **kwargs: Argumentos adicionales para requests

        Returns:
            Response object o None si falla
        """
        for attempt in range(self.config.RETRY_ATTEMPTS):
            try:
                self._random_delay()
                response = self.session.request(
                    method,
                    url,
                    timeout=self.config.REQUEST_TIMEOUT,
                    **kwargs
                )
                response.raise_for_status()
                return response
            except requests.RequestException as e:
                logger.warning(f"Intento {attempt + 1}/{self.config.RETRY_ATTEMPTS} falló: {e}")
                if attempt < self.config.RETRY_ATTEMPTS - 1:
                    time.sleep(2 ** attempt)  # Backoff exponencial

        logger.error(f"Falló después de {self.config.RETRY_ATTEMPTS} intentos: {url}")
        return None

    def _get_page_with_selenium(self, url: str) -> Optional[str]:
        """
        Obtiene el contenido de una página usando Selenium.

        Args:
            url: URL a cargar

        Returns:
            HTML de la página o None
        """
        if not self.driver:
            self.driver = self._init_selenium()

        try:
            self.driver.get(url)

            # Esperar a que cargue el contenido
            WebDriverWait(self.driver, 20).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )

            # Scroll para cargar contenido lazy
            self._scroll_page()

            return self.driver.page_source
        except Exception as e:
            logger.error(f"Error en Selenium: {e}")
            return None

    def _scroll_page(self):
        """Hace scroll gradual en la página para cargar contenido lazy."""
        if not self.driver:
            return

        total_height = self.driver.execute_script("return document.body.scrollHeight")
        viewport_height = self.driver.execute_script("return window.innerHeight")

        current_position = 0
        while current_position < total_height:
            current_position += viewport_height // 2
            self.driver.execute_script(f"window.scrollTo(0, {current_position});")
            time.sleep(0.5)

        # Volver al inicio
        self.driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(1)

    # =========================================================================
    # EXTRACCIÓN DE PRODUCTOS
    # =========================================================================

    def get_category_products(self, category_slug: str) -> List[str]:
        """
        Obtiene las URLs de productos de una categoría.

        Args:
            category_slug: Slug de la categoría

        Returns:
            Lista de URLs de productos
        """
        product_urls = []
        page = 1

        while True:
            url = f"{self.config.BASE_URL}/cuidados/{category_slug}/?page={page}"
            logger.info(f"Scrapeando categoría: {category_slug}, página {page}")

            if self.use_selenium:
                html = self._get_page_with_selenium(url)
            else:
                response = self._make_request(url)
                html = response.text if response else None

            if not html:
                break

            soup = BeautifulSoup(html, "html.parser")

            # Buscar links de productos
            product_links = self._extract_product_links(soup)

            if not product_links:
                logger.info(f"No más productos en página {page}")
                break

            product_urls.extend(product_links)
            logger.info(f"Encontrados {len(product_links)} productos en página {page}")

            page += 1

            # Límite de seguridad
            if page > 50:
                logger.warning("Límite de páginas alcanzado")
                break

        return list(set(product_urls))  # Eliminar duplicados

    def _extract_product_links(self, soup: BeautifulSoup) -> List[str]:
        """
        Extrae links de productos del HTML.

        Args:
            soup: BeautifulSoup object

        Returns:
            Lista de URLs de productos
        """
        links = []

        # Selectores comunes para productos Sephora
        selectors = [
            'a[data-comp*="ProductTile"]',
            'a[href*="/produto/"]',
            'a.css-ix8km1',  # Clase común de Sephora
            '.product-tile a',
            '[data-at="product_tile"] a',
        ]

        for selector in selectors:
            elements = soup.select(selector)
            for elem in elements:
                href = elem.get("href", "")
                if href and "/produto/" in href:
                    full_url = urljoin(self.config.BASE_URL, href)
                    links.append(full_url)

        return links

    def scrape_product(self, url: str, category: str = "") -> Optional[Product]:
        """
        Extrae información de un producto.

        Args:
            url: URL del producto
            category: Categoría del producto

        Returns:
            Objeto Product o None
        """
        logger.info(f"Scrapeando producto: {url}")

        if self.use_selenium:
            html = self._get_page_with_selenium(url)
        else:
            response = self._make_request(url)
            html = response.text if response else None

        if not html:
            return None

        soup = BeautifulSoup(html, "html.parser")

        product = Product()
        product.product_url = url
        product.secondary_category = category

        # Extraer ID del producto de la URL
        product.product_id = self._extract_product_id(url)

        # Nombre del producto
        product.product_name = self._extract_text(soup, [
            'h1[data-at="product_name"]',
            'h1.product-name',
            'span[data-at="product_name"]',
            'h1',
        ])

        # Marca
        product.brand_name = self._extract_text(soup, [
            'a[data-at="brand_name"]',
            'span[data-at="brand_name"]',
            '.brand-name',
            'a.css-1t8r3k',
        ])

        # Precio
        price_text = self._extract_text(soup, [
            'span[data-at="price"]',
            '.price',
            '[data-comp="Price"]',
        ])
        product.price_usd = self._parse_price(price_text)

        # Rating
        rating_text = self._extract_text(soup, [
            '[data-at="average_rating"]',
            '.rating',
            '[data-comp="Rating"]',
        ])
        product.rating = self._parse_rating(rating_text)

        # Número de reviews
        reviews_text = self._extract_text(soup, [
            '[data-at="review_count"]',
            '.reviews-count',
            'a[href*="reviews"]',
        ])
        product.reviews = self._parse_number(reviews_text)

        # Loves/Likes
        loves_text = self._extract_text(soup, [
            '[data-at="product_love_count"]',
            '.love-count',
        ])
        product.loves_count = self._parse_number(loves_text)

        # Tamaño
        product.size = self._extract_text(soup, [
            '[data-at="product_size"]',
            '.size',
            '[data-comp="SizeAndItemNumber"]',
        ])

        # Ingredientes
        product.ingredients = self._extract_ingredients(soup)

        # Highlights/Beneficios
        product.highlights = self._extract_highlights(soup)

        # Badges (nuevo, exclusivo, etc.)
        badges = self._extract_badges(soup)
        product.new = "novo" in badges.lower() or "new" in badges.lower()
        product.limited_edition = "edição limitada" in badges.lower() or "limited" in badges.lower()
        product.sephora_exclusive = "exclusivo" in badges.lower() or "exclusive" in badges.lower()
        product.online_only = "online only" in badges.lower() or "só online" in badges.lower()

        # Imagen
        product.image_url = self._extract_image_url(soup)

        # Extraer datos de JSON embebido si existe
        self._extract_from_json_ld(soup, product)

        return product

    def _extract_product_id(self, url: str) -> str:
        """Extrae el ID del producto de la URL."""
        # Patrón: /produto/nome-produto-P12345
        match = re.search(r'P(\d{5,})', url)
        if match:
            return f"P{match.group(1)}"

        # Alternativa: último segmento de la URL
        path = urlparse(url).path
        segments = [s for s in path.split('/') if s]
        if segments:
            return segments[-1]

        return ""

    def _extract_text(self, soup: BeautifulSoup, selectors: List[str]) -> str:
        """Extrae texto usando múltiples selectores."""
        for selector in selectors:
            elem = soup.select_one(selector)
            if elem:
                return elem.get_text(strip=True)
        return ""

    def _parse_price(self, text: str) -> float:
        """Parsea un precio del texto."""
        if not text:
            return 0.0
        # Remover símbolos de moneda y convertir
        numbers = re.findall(r'[\d.,]+', text)
        if numbers:
            price_str = numbers[0].replace('.', '').replace(',', '.')
            try:
                return float(price_str)
            except ValueError:
                pass
        return 0.0

    def _parse_rating(self, text: str) -> float:
        """Parsea un rating del texto."""
        if not text:
            return 0.0
        numbers = re.findall(r'[\d.,]+', text)
        if numbers:
            try:
                return float(numbers[0].replace(',', '.'))
            except ValueError:
                pass
        return 0.0

    def _parse_number(self, text: str) -> int:
        """Parsea un número del texto."""
        if not text:
            return 0
        numbers = re.findall(r'\d+', text.replace('.', '').replace(',', ''))
        if numbers:
            try:
                return int(numbers[0])
            except ValueError:
                pass
        return 0

    def _extract_ingredients(self, soup: BeautifulSoup) -> str:
        """Extrae la lista de ingredientes."""
        selectors = [
            '[data-at="ingredients"]',
            '#ingredients',
            '.ingredients-content',
            'div[data-comp*="Ingredients"]',
        ]

        for selector in selectors:
            elem = soup.select_one(selector)
            if elem:
                text = elem.get_text(strip=True)
                # Limpiar el texto
                text = re.sub(r'\s+', ' ', text)
                return text

        return ""

    def _extract_highlights(self, soup: BeautifulSoup) -> str:
        """Extrae los highlights/beneficios del producto."""
        highlights = []

        selectors = [
            '[data-at="highlights"] li',
            '.highlights li',
            '[data-comp*="Highlight"] li',
        ]

        for selector in selectors:
            elements = soup.select(selector)
            for elem in elements:
                text = elem.get_text(strip=True)
                if text:
                    highlights.append(text)

        return ", ".join(highlights)

    def _extract_badges(self, soup: BeautifulSoup) -> str:
        """Extrae badges del producto."""
        badges = []

        selectors = [
            '[data-at="product_badge"]',
            '.product-badge',
            '.badge',
        ]

        for selector in selectors:
            elements = soup.select(selector)
            for elem in elements:
                text = elem.get_text(strip=True)
                if text:
                    badges.append(text)

        return ", ".join(badges)

    def _extract_image_url(self, soup: BeautifulSoup) -> str:
        """Extrae la URL de la imagen principal."""
        selectors = [
            'img[data-at="product_image"]',
            '.product-image img',
            'img.css-1irf7bm',
        ]

        for selector in selectors:
            elem = soup.select_one(selector)
            if elem:
                src = elem.get("src") or elem.get("data-src")
                if src:
                    return urljoin(self.config.BASE_URL, src)

        return ""

    def _extract_from_json_ld(self, soup: BeautifulSoup, product: Product):
        """Extrae datos del JSON-LD embebido."""
        scripts = soup.select('script[type="application/ld+json"]')

        for script in scripts:
            try:
                data = json.loads(script.string)

                if isinstance(data, dict):
                    if data.get("@type") == "Product":
                        if not product.product_name:
                            product.product_name = data.get("name", "")
                        if not product.brand_name:
                            brand = data.get("brand", {})
                            product.brand_name = brand.get("name", "") if isinstance(brand, dict) else str(brand)
                        if not product.image_url:
                            product.image_url = data.get("image", "")

                        # Ofertas/precios
                        offers = data.get("offers", {})
                        if isinstance(offers, dict) and not product.price_usd:
                            product.price_usd = self._parse_price(str(offers.get("price", "")))

                        # Rating agregado
                        agg_rating = data.get("aggregateRating", {})
                        if isinstance(agg_rating, dict):
                            if not product.rating:
                                product.rating = float(agg_rating.get("ratingValue", 0))
                            if not product.reviews:
                                product.reviews = int(agg_rating.get("reviewCount", 0))

            except (json.JSONDecodeError, TypeError, ValueError):
                continue

    # =========================================================================
    # EXTRACCIÓN DE REVIEWS
    # =========================================================================

    def scrape_reviews(self, product_id: str, product_name: str = "", brand_name: str = "") -> List[Review]:
        """
        Extrae reviews de un producto usando la API de BazaarVoice.

        Args:
            product_id: ID del producto
            product_name: Nombre del producto (para referencia)
            brand_name: Nombre de la marca

        Returns:
            Lista de objetos Review
        """
        reviews = []
        offset = 0

        logger.info(f"Extrayendo reviews para {product_id}")

        while len(reviews) < self.config.MAX_REVIEWS_PER_PRODUCT:
            params = {
                "Filter": f"ProductId:{product_id}",
                "Sort": "Helpfulness:desc",
                "Limit": self.config.REVIEWS_PER_PAGE,
                "Offset": offset,
                "Include": "Products,Comments",
                "Stats": "Reviews",
                "passkey": self.config.BAZAARVOICE_PASSKEY,
                "apiversion": "5.4",
                "Locale": "pt_BR",
            }

            response = self._make_request(
                self.config.BAZAARVOICE_API,
                params=params
            )

            if not response:
                break

            try:
                data = response.json()
            except json.JSONDecodeError:
                logger.error("Error decodificando respuesta JSON de BazaarVoice")
                break

            # Verificar si hay resultados
            results = data.get("Results", [])
            if not results:
                break

            # Procesar cada review
            for review_data in results:
                review = self._parse_review(review_data, product_id, product_name, brand_name)
                if review:
                    reviews.append(review)

            # Verificar si hay más páginas
            total_results = data.get("TotalResults", 0)
            if offset + len(results) >= total_results:
                break

            offset += self.config.REVIEWS_PER_PAGE

            logger.info(f"  - {len(reviews)}/{total_results} reviews extraídos")

        logger.info(f"Total reviews para {product_id}: {len(reviews)}")
        return reviews

    def _parse_review(self, data: Dict, product_id: str, product_name: str, brand_name: str) -> Optional[Review]:
        """
        Parsea los datos de una review.

        Args:
            data: Datos crudos de la review
            product_id: ID del producto
            product_name: Nombre del producto
            brand_name: Nombre de la marca

        Returns:
            Objeto Review o None
        """
        try:
            review = Review()

            # IDs
            review.author_id = data.get("AuthorId", "")
            review.product_id = product_id
            review.product_name = product_name
            review.brand_name = brand_name

            # Rating y recomendación
            review.rating = int(data.get("Rating", 0))
            review.is_recommended = data.get("IsRecommended", True)

            # Feedback
            review.total_pos_feedback_count = int(data.get("TotalPositiveFeedbackCount", 0))
            review.total_neg_feedback_count = int(data.get("TotalNegativeFeedbackCount", 0))
            review.total_feedback_count = int(data.get("TotalFeedbackCount", 0))

            # Calcular helpfulness
            if review.total_feedback_count > 0:
                review.helpfulness = review.total_pos_feedback_count / review.total_feedback_count

            # Fecha
            submission_time = data.get("SubmissionTime", "")
            if submission_time:
                # Formato: 2024-01-15T10:30:00.000+00:00
                review.submission_time = submission_time[:10]  # Solo fecha

            # Texto
            review.review_title = data.get("Title", "")
            review.review_text = data.get("ReviewText", "")

            # Datos contextuales del usuario
            context_data = data.get("ContextDataValues", {})

            # Skin tone
            skin_tone = context_data.get("skinTone", {})
            review.skin_tone = skin_tone.get("Value", "") if isinstance(skin_tone, dict) else ""

            # Eye color
            eye_color = context_data.get("eyeColor", {})
            review.eye_color = eye_color.get("Value", "") if isinstance(eye_color, dict) else ""

            # Skin type
            skin_type = context_data.get("skinType", {})
            review.skin_type = skin_type.get("Value", "") if isinstance(skin_type, dict) else ""

            # Hair color
            hair_color = context_data.get("hairColor", {})
            review.hair_color = hair_color.get("Value", "") if isinstance(hair_color, dict) else ""

            return review

        except Exception as e:
            logger.error(f"Error parseando review: {e}")
            return None

    # =========================================================================
    # EXPORTACIÓN DE DATOS
    # =========================================================================

    def export_to_csv(self, filename_prefix: str = "sephora_brazil"):
        """
        Exporta los datos a archivos CSV compatibles con Kaggle.

        Args:
            filename_prefix: Prefijo para los nombres de archivo
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Exportar productos
        if self.products:
            products_file = os.path.join(
                self.config.OUTPUT_DIR,
                f"{filename_prefix}_products_{timestamp}.csv"
            )
            products_df = pd.DataFrame([asdict(p) for p in self.products])
            products_df.to_csv(products_file, index=False, encoding='utf-8-sig')
            logger.info(f"Productos exportados: {products_file} ({len(self.products)} registros)")

        # Exportar reviews
        if self.reviews:
            reviews_file = os.path.join(
                self.config.OUTPUT_DIR,
                f"{filename_prefix}_reviews_{timestamp}.csv"
            )
            reviews_df = pd.DataFrame([asdict(r) for r in self.reviews])
            reviews_df.to_csv(reviews_file, index=False, encoding='utf-8-sig')
            logger.info(f"Reviews exportados: {reviews_file} ({len(self.reviews)} registros)")

        return {
            "products_file": products_file if self.products else None,
            "reviews_file": reviews_file if self.reviews else None,
        }

    def export_to_json(self, filename_prefix: str = "sephora_brazil"):
        """
        Exporta los datos a archivos JSON.

        Args:
            filename_prefix: Prefijo para los nombres de archivo
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Exportar productos
        if self.products:
            products_file = os.path.join(
                self.config.OUTPUT_DIR,
                f"{filename_prefix}_products_{timestamp}.json"
            )
            with open(products_file, 'w', encoding='utf-8') as f:
                json.dump([asdict(p) for p in self.products], f, ensure_ascii=False, indent=2)
            logger.info(f"Productos exportados: {products_file}")

        # Exportar reviews
        if self.reviews:
            reviews_file = os.path.join(
                self.config.OUTPUT_DIR,
                f"{filename_prefix}_reviews_{timestamp}.json"
            )
            with open(reviews_file, 'w', encoding='utf-8') as f:
                json.dump([asdict(r) for r in self.reviews], f, ensure_ascii=False, indent=2)
            logger.info(f"Reviews exportados: {reviews_file}")

    # =========================================================================
    # EJECUCIÓN PRINCIPAL
    # =========================================================================

    def run(self, categories: Optional[List[str]] = None, scrape_reviews: bool = True):
        """
        Ejecuta el scraper completo.

        Args:
            categories: Lista de categorías a scrapear (None = todas)
            scrape_reviews: Si extraer reviews de cada producto
        """
        logger.info("=" * 60)
        logger.info("INICIANDO SEPHORA BRAZIL SCRAPER")
        logger.info("=" * 60)

        # Categorías a procesar
        if categories is None:
            categories = list(self.config.SKINCARE_CATEGORIES.keys())

        all_product_urls = []

        # 1. Recolectar URLs de productos por categoría
        logger.info("\n[1/3] RECOLECTANDO URLs DE PRODUCTOS...")
        for category_slug in tqdm(categories, desc="Categorías"):
            category_name = self.config.SKINCARE_CATEGORIES.get(category_slug, category_slug)
            urls = self.get_category_products(category_slug)

            for url in urls:
                all_product_urls.append((url, category_name))

            logger.info(f"  {category_name}: {len(urls)} productos")

        # Eliminar duplicados manteniendo la primera categoría
        seen_urls = set()
        unique_products = []
        for url, category in all_product_urls:
            if url not in seen_urls:
                seen_urls.add(url)
                unique_products.append((url, category))

        logger.info(f"\nTotal productos únicos: {len(unique_products)}")

        # 2. Scrapear información de cada producto
        logger.info("\n[2/3] EXTRAYENDO INFORMACIÓN DE PRODUCTOS...")
        for url, category in tqdm(unique_products, desc="Productos"):
            product = self.scrape_product(url, category)
            if product:
                self.products.append(product)

        logger.info(f"Productos extraídos: {len(self.products)}")

        # 3. Scrapear reviews
        if scrape_reviews:
            logger.info("\n[3/3] EXTRAYENDO REVIEWS...")
            for product in tqdm(self.products, desc="Reviews"):
                if product.product_id:
                    reviews = self.scrape_reviews(
                        product.product_id,
                        product.product_name,
                        product.brand_name
                    )
                    self.reviews.extend(reviews)

            logger.info(f"Reviews extraídos: {len(self.reviews)}")

        # 4. Exportar datos
        logger.info("\n[4/4] EXPORTANDO DATOS...")
        files = self.export_to_csv()
        self.export_to_json()

        # Cerrar Selenium
        if self.driver:
            self.driver.quit()

        logger.info("\n" + "=" * 60)
        logger.info("SCRAPING COMPLETADO")
        logger.info(f"  - Productos: {len(self.products)}")
        logger.info(f"  - Reviews: {len(self.reviews)}")
        logger.info(f"  - Archivos en: {self.config.OUTPUT_DIR}/")
        logger.info("=" * 60)

        return files

    def run_sample(self, max_products: int = 10, max_reviews_per_product: int = 50):
        """
        Ejecuta una muestra pequeña para pruebas.

        Args:
            max_products: Número máximo de productos
            max_reviews_per_product: Reviews máximos por producto
        """
        logger.info("Ejecutando modo de prueba...")

        # Modificar configuración temporal
        original_max_reviews = self.config.MAX_REVIEWS_PER_PRODUCT
        self.config.MAX_REVIEWS_PER_PRODUCT = max_reviews_per_product

        # Scrapear solo una categoría
        categories = ["hidratantes"]

        # Obtener URLs
        urls = self.get_category_products(categories[0])[:max_products]

        for url in tqdm(urls, desc="Productos"):
            product = self.scrape_product(url, "Hidratantes")
            if product:
                self.products.append(product)

                # Obtener reviews
                reviews = self.scrape_reviews(
                    product.product_id,
                    product.product_name,
                    product.brand_name
                )
                self.reviews.extend(reviews)

        # Restaurar configuración
        self.config.MAX_REVIEWS_PER_PRODUCT = original_max_reviews

        # Exportar
        files = self.export_to_csv("sephora_sample")

        if self.driver:
            self.driver.quit()

        return files


# =============================================================================
# SCRIPT ALTERNATIVO SIN SELENIUM (Más ligero)
# =============================================================================

class SephoraLightScraper(SephoraBrazilScraper):
    """
    Versión ligera del scraper que no requiere Selenium.
    Usa solo requests y BeautifulSoup.

    Nota: Puede tener limitaciones con contenido renderizado por JavaScript.
    """

    def __init__(self):
        super().__init__(use_selenium=False)
        logger.info("Usando versión ligera sin Selenium")

    def get_category_products(self, category_slug: str) -> List[str]:
        """Versión alternativa usando la API interna de Sephora."""
        product_urls = []

        # Intentar acceder a la API de búsqueda de Sephora
        api_url = f"{self.config.BASE_URL}/api/search"

        params = {
            "q": "",
            "category": f"cuidados/{category_slug}",
            "page": 1,
            "pageSize": 48,
        }

        page = 1
        while True:
            params["page"] = page

            response = self._make_request(api_url, params=params)

            if not response:
                # Fallback: usar scraping tradicional
                return super().get_category_products(category_slug)

            try:
                data = response.json()
                products = data.get("products", [])

                if not products:
                    break

                for product in products:
                    url = product.get("url", "")
                    if url:
                        product_urls.append(urljoin(self.config.BASE_URL, url))

                # Verificar paginación
                total_pages = data.get("pagination", {}).get("totalPages", 1)
                if page >= total_pages:
                    break

                page += 1

            except (json.JSONDecodeError, KeyError):
                # Fallback
                return super().get_category_products(category_slug)

        return product_urls


# =============================================================================
# UTILIDADES
# =============================================================================

def print_dataset_info():
    """Imprime información sobre el formato del dataset."""
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    SEPHORA BRAZIL SCRAPER - DATASET INFO                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  Este scraper genera datos compatibles con el dataset de Kaggle:             ║
║  https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews
║                                                                              ║
║  ARCHIVO DE PRODUCTOS (products.csv):                                        ║
║  ─────────────────────────────────────                                       ║
║  • product_id          - ID único del producto                               ║
║  • product_name        - Nombre del producto                                 ║
║  • brand_id            - ID de la marca                                      ║
║  • brand_name          - Nombre de la marca                                  ║
║  • loves_count         - Número de "loves" / favoritos                       ║
║  • rating              - Rating promedio (0-5)                               ║
║  • reviews             - Número total de reviews                             ║
║  • size                - Tamaño/contenido                                    ║
║  • ingredients         - Lista de ingredientes                               ║
║  • price_usd           - Precio en USD                                       ║
║  • limited_edition     - Si es edición limitada                              ║
║  • new                 - Si es producto nuevo                                ║
║  • online_only         - Si solo está disponible online                      ║
║  • sephora_exclusive   - Si es exclusivo de Sephora                          ║
║  • highlights          - Beneficios destacados                               ║
║  • primary_category    - Categoría principal (Skincare)                      ║
║  • secondary_category  - Subcategoría                                        ║
║                                                                              ║
║  ARCHIVO DE REVIEWS (reviews.csv):                                           ║
║  ─────────────────────────────────                                           ║
║  • author_id           - ID del autor                                        ║
║  • rating              - Rating dado (1-5)                                   ║
║  • is_recommended      - Si recomienda el producto                           ║
║  • helpfulness         - Ratio de utilidad (0-1)                             ║
║  • total_feedback_count     - Total de feedback recibido                     ║
║  • total_pos_feedback_count - Feedback positivo                              ║
║  • total_neg_feedback_count - Feedback negativo                              ║
║  • submission_time     - Fecha del review                                    ║
║  • review_title        - Título del review                                   ║
║  • review_text         - Texto del review                                    ║
║  • skin_tone           - Tono de piel del autor                              ║
║  • eye_color           - Color de ojos del autor                             ║
║  • skin_type           - Tipo de piel del autor                              ║
║  • hair_color          - Color de cabello del autor                          ║
║  • product_id          - ID del producto                                     ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Sephora Brazil Scraper - Extrae productos y reviews de Skin Care"
    )

    parser.add_argument(
        "--mode",
        choices=["full", "sample", "info"],
        default="sample",
        help="Modo de ejecución: full (completo), sample (prueba), info (mostrar info)"
    )

    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Categorías específicas a scrapear"
    )

    parser.add_argument(
        "--no-reviews",
        action="store_true",
        help="No extraer reviews (solo productos)"
    )

    parser.add_argument(
        "--no-selenium",
        action="store_true",
        help="Usar versión ligera sin Selenium"
    )

    parser.add_argument(
        "--max-products",
        type=int,
        default=10,
        help="Máximo de productos en modo sample"
    )

    args = parser.parse_args()

    if args.mode == "info":
        print_dataset_info()
    else:
        # Crear scraper
        if args.no_selenium:
            scraper = SephoraLightScraper()
        else:
            scraper = SephoraBrazilScraper()

        # Ejecutar
        if args.mode == "sample":
            scraper.run_sample(max_products=args.max_products)
        else:
            scraper.run(
                categories=args.categories,
                scrape_reviews=not args.no_reviews
            )
