#!/usr/bin/env python3
"""
Ejemplos de uso del Sephora Brazil Scraper
==========================================

Este archivo muestra diferentes formas de usar el scraper.
"""

from sephora_brazil_scraper import (
    SephoraBrazilScraper,
    SephoraLightScraper,
    print_dataset_info,
    Config
)


def ejemplo_basico():
    """
    Ejemplo 1: Ejecución básica con muestra pequeña
    -----------------------------------------------
    Ideal para probar que todo funciona correctamente.
    """
    print("\n" + "=" * 60)
    print("EJEMPLO 1: Muestra básica")
    print("=" * 60)

    # Crear scraper con Selenium (recomendado)
    scraper = SephoraBrazilScraper(use_selenium=True)

    # Ejecutar muestra pequeña: 5 productos, 20 reviews máximo por producto
    files = scraper.run_sample(
        max_products=5,
        max_reviews_per_product=20
    )

    print(f"\nArchivos generados:")
    print(f"  - Productos: {files.get('products_file')}")
    print(f"  - Reviews: {files.get('reviews_file')}")


def ejemplo_categoria_especifica():
    """
    Ejemplo 2: Scrapear una categoría específica
    --------------------------------------------
    Útil cuando solo necesitas datos de una subcategoría.
    """
    print("\n" + "=" * 60)
    print("EJEMPLO 2: Categoría específica (Hidratantes)")
    print("=" * 60)

    scraper = SephoraBrazilScraper()

    # Solo la categoría de hidratantes
    files = scraper.run(
        categories=["hidratantes"],
        scrape_reviews=True
    )

    print(f"\nProductos extraídos: {len(scraper.products)}")
    print(f"Reviews extraídos: {len(scraper.reviews)}")


def ejemplo_multiples_categorias():
    """
    Ejemplo 3: Múltiples categorías
    -------------------------------
    Para obtener un dataset más completo.
    """
    print("\n" + "=" * 60)
    print("EJEMPLO 3: Múltiples categorías")
    print("=" * 60)

    scraper = SephoraBrazilScraper()

    # Seleccionar categorías de interés
    categorias = [
        "hidratantes",
        "limpeza-facial",
        "tratamentos",
        "anti-idade"
    ]

    files = scraper.run(
        categories=categorias,
        scrape_reviews=True
    )

    print(f"\nResumen:")
    print(f"  - Total productos: {len(scraper.products)}")
    print(f"  - Total reviews: {len(scraper.reviews)}")


def ejemplo_sin_selenium():
    """
    Ejemplo 4: Versión ligera sin Selenium
    --------------------------------------
    Para ambientes donde no se puede usar Selenium.
    """
    print("\n" + "=" * 60)
    print("EJEMPLO 4: Sin Selenium (versión ligera)")
    print("=" * 60)

    # Usar la versión ligera
    scraper = SephoraLightScraper()

    files = scraper.run_sample(max_products=3)

    print(f"\nArchivos generados: {files}")


def ejemplo_solo_productos():
    """
    Ejemplo 5: Solo extraer productos (sin reviews)
    ------------------------------------------------
    Más rápido si solo necesitas información de productos.
    """
    print("\n" + "=" * 60)
    print("EJEMPLO 5: Solo productos")
    print("=" * 60)

    scraper = SephoraBrazilScraper()

    files = scraper.run(
        categories=["mascaras-faciais"],
        scrape_reviews=False  # No extraer reviews
    )

    print(f"\nProductos extraídos: {len(scraper.products)}")


def ejemplo_analisis_datos():
    """
    Ejemplo 6: Análisis de los datos extraídos
    ------------------------------------------
    Muestra cómo trabajar con los datos después de extraerlos.
    """
    print("\n" + "=" * 60)
    print("EJEMPLO 6: Análisis de datos")
    print("=" * 60)

    import pandas as pd

    scraper = SephoraBrazilScraper()
    scraper.run_sample(max_products=10, max_reviews_per_product=30)

    # Convertir a DataFrames
    products_df = pd.DataFrame([
        {
            'product_id': p.product_id,
            'product_name': p.product_name,
            'brand_name': p.brand_name,
            'rating': p.rating,
            'reviews_count': p.reviews,
            'price': p.price_usd,
            'category': p.secondary_category
        }
        for p in scraper.products
    ])

    reviews_df = pd.DataFrame([
        {
            'product_id': r.product_id,
            'rating': r.rating,
            'skin_type': r.skin_type,
            'is_recommended': r.is_recommended,
            'review_text': r.review_text[:100] + '...' if len(r.review_text) > 100 else r.review_text
        }
        for r in scraper.reviews
    ])

    print("\n--- PRODUCTOS ---")
    print(products_df.to_string())

    print("\n--- REVIEWS ---")
    print(reviews_df.head(10).to_string())

    # Estadísticas
    if not reviews_df.empty:
        print("\n--- ESTADÍSTICAS ---")
        print(f"Rating promedio: {reviews_df['rating'].mean():.2f}")
        print(f"Reviews por tipo de piel:")
        print(reviews_df['skin_type'].value_counts())


def ejemplo_configuracion_personalizada():
    """
    Ejemplo 7: Configuración personalizada
    --------------------------------------
    Modificar parámetros del scraper.
    """
    print("\n" + "=" * 60)
    print("EJEMPLO 7: Configuración personalizada")
    print("=" * 60)

    scraper = SephoraBrazilScraper()

    # Modificar configuración
    scraper.config.DELAY_BETWEEN_REQUESTS = (2, 5)  # Más lento para evitar bloqueos
    scraper.config.MAX_REVIEWS_PER_PRODUCT = 100    # Menos reviews por producto
    scraper.config.RETRY_ATTEMPTS = 5              # Más reintentos
    scraper.config.OUTPUT_DIR = "mi_directorio_personalizado"

    # Crear directorio
    import os
    os.makedirs(scraper.config.OUTPUT_DIR, exist_ok=True)

    files = scraper.run_sample(max_products=3)
    print(f"\nArchivos en: {scraper.config.OUTPUT_DIR}/")


def mostrar_categorias_disponibles():
    """
    Muestra las categorías de Skin Care disponibles.
    """
    print("\n" + "=" * 60)
    print("CATEGORÍAS DISPONIBLES")
    print("=" * 60)

    config = Config()

    print("\nCategorías de Skin Care en Sephora Brazil:")
    for slug, nombre in config.SKINCARE_CATEGORIES.items():
        print(f"  • {slug:25s} -> {nombre}")

    print("\nUso:")
    print('  scraper.run(categories=["hidratantes", "anti-idade"])')


# =============================================================================
# MENÚ PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                       SEPHORA BRAZIL SCRAPER - EJEMPLOS                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  Seleccione un ejemplo para ejecutar:                                        ║
║                                                                              ║
║  0. Mostrar información del dataset                                          ║
║  1. Ejemplo básico (muestra pequeña)                                         ║
║  2. Categoría específica (Hidratantes)                                       ║
║  3. Múltiples categorías                                                     ║
║  4. Sin Selenium (versión ligera)                                            ║
║  5. Solo productos (sin reviews)                                             ║
║  6. Análisis de datos                                                        ║
║  7. Configuración personalizada                                              ║
║  8. Mostrar categorías disponibles                                           ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)

    try:
        opcion = input("Seleccione una opción (0-8): ").strip()

        ejemplos = {
            "0": print_dataset_info,
            "1": ejemplo_basico,
            "2": ejemplo_categoria_especifica,
            "3": ejemplo_multiples_categorias,
            "4": ejemplo_sin_selenium,
            "5": ejemplo_solo_productos,
            "6": ejemplo_analisis_datos,
            "7": ejemplo_configuracion_personalizada,
            "8": mostrar_categorias_disponibles,
        }

        if opcion in ejemplos:
            ejemplos[opcion]()
        else:
            print("Opción no válida. Ejecutando ejemplo básico...")
            ejemplo_basico()

    except KeyboardInterrupt:
        print("\n\nEjecución cancelada por el usuario.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
