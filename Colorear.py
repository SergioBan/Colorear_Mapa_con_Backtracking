"""
Coloreo de mapa usando backtracking con 3 colores
Detecta las líneas que delimitan regiones y usa flood fill para identificarlas
Usa PIL/Pillow y scipy para procesamiento de imágenes
"""

from PIL import Image, ImageDraw
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import ndimage
from collections import deque

class MapColoring:
    def __init__(self, regions, adjacencies):
        """
        regions: lista de nombres de regiones
        adjacencies: diccionario donde cada región tiene lista de vecinos
        """
        self.regions = regions
        self.adjacencies = adjacencies
        self.colors = ['red', 'blue', 'green']
        self.solution = {}

    def is_valid(self, region, color):
        """
        Verifica si se puede asignar un color a una región
        sin conflictos con sus vecinos
        """
        for neighbor in self.adjacencies.get(region, []):
            if neighbor in self.solution and self.solution[neighbor] == color:
                return False
        return True

    def backtrack(self, region_index):
        """
        Algoritmo de backtracking para colorear el mapa
        """
        # Caso base: todas las regiones han sido coloreadas
        if region_index == len(self.regions):
            return True

        current_region = self.regions[region_index]

        # Probar cada color
        for color in self.colors:
            if self.is_valid(current_region, color):
                # Asignar color
                self.solution[current_region] = color

                # Recursión para la siguiente región
                if self.backtrack(region_index + 1):
                    return True

                # Backtrack: deshacer la asignación
                del self.solution[current_region]

        return False

    def solve(self):
        """
        Resuelve el problema de coloreo
        """
        if self.backtrack(0):
            return self.solution
        else:
            return None

    def print_solution(self):
        """
        Imprime la solución de forma legible
        """
        if not self.solution:
            print("No se encontró solución")
            return

        print("\n" + "="*50)
        print("SOLUCIÓN DEL COLOREO DEL MAPA")
        print("="*50)
        color_names = {'red': 'Rojo', 'blue': 'Azul', 'green': 'Verde'}
        for region, color in self.solution.items():
            print(f"Región {region:3} -> {color_names[color]}")
        print("="*50)

        # Verificar que la solución es válida
        self.verify_solution()

    def verify_solution(self):
        """
        Verifica que ningún vecino tenga el mismo color
        """
        print("\nVerificación de la solución:")
        valid = True
        for region in self.regions:
            for neighbor in self.adjacencies.get(region, []):
                if self.solution[region] == self.solution[neighbor]:
                    print(f"ERROR: Región {region} y Región {neighbor} tienen el mismo color!")
                    valid = False

        if valid:
            print("✓ La solución es válida: ningún territorio colindante tiene el mismo color")
        print()


def detect_borders(image_path):
    """
    Detecta las líneas que delimitan las regiones del mapa
    Retorna una imagen binaria donde True = línea divisoria
    """
    # Leer la imagen
    img = Image.open(image_path)
    print(f"✓ Imagen cargada: {img.size[0]}x{img.size[1]} pixels")

    # Convertir a escala de grises
    gray = img.convert('L')
    gray_array = np.array(gray)

    # Detectar bordes: píxeles más oscuros que el umbral son bordes
    # Usar un umbral intermedio para capturar las líneas sin incluir ruido
    threshold = 250  # Muy permisivo para capturar líneas tenues
    borders = gray_array < threshold

    # Dilatar MODERADAMENTE los bordes - balance crítico
    struct = ndimage.generate_binary_structure(2, 1)  # Conectividad 4 (más conservadora)
    borders = ndimage.binary_dilation(borders, structure=struct, iterations=2)  # Solo 2 iteraciones

    # Cerrar pequeños huecos en las líneas sin engrosar demasiado
    struct_close = ndimage.generate_binary_structure(2, 1)
    borders = ndimage.binary_closing(borders, structure=struct_close, iterations=1)

    print(f"✓ Bordes detectados (umbral: {threshold})")

    # Guardar imagen de debug con los bordes detectados
    border_img = Image.fromarray((borders * 255).astype(np.uint8))
    border_img.save('debug_borders.png')
    print("✓ Bordes guardados en 'debug_borders.png'")

    # Contar píxeles de borde vs total
    border_pixels = np.sum(borders)
    total_pixels = borders.size
    print(f"  Píxeles de borde: {border_pixels} ({border_pixels/total_pixels*100:.2f}%)")

    return img, borders, gray_array


def flood_fill_regions(borders, start_points=None):
    """
    Usa flood fill para identificar todas las regiones cerradas por los bordes
    """
    height, width = borders.shape

    # Crear máscara de regiones visitadas
    visited = np.zeros_like(borders, dtype=bool)
    visited[borders] = True  # Los bordes ya están "visitados"

    # Lista para almacenar todas las regiones encontradas
    regions = []
    region_id = 0

    print("\nBuscando regiones con flood fill...")

    # Buscar TODOS los puntos no visitados en toda la imagen
    # Recorrer TODA la imagen píxel por píxel para no perderse ninguna región
    for y in range(height):
        for x in range(width):
            # Si encontramos un píxel no visitado que no es borde
            if not visited[y, x] and not borders[y, x]:
                # Hacer flood fill desde este punto para encontrar toda la región
                region_mask = np.zeros_like(borders, dtype=bool)
                queue = deque([(y, x)])
                visited[y, x] = True
                region_pixels = []

                while queue:
                    cy, cx = queue.popleft()
                    region_mask[cy, cx] = True
                    region_pixels.append((cy, cx))

                    # Explorar vecinos (4-conectividad)
                    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ny, nx = cy + dy, cx + dx

                        # Verificar límites
                        if 0 <= ny < height and 0 <= nx < width:
                            # Si no está visitado y no es borde
                            if not visited[ny, nx] and not borders[ny, nx]:
                                visited[ny, nx] = True
                                queue.append((ny, nx))

                # Guardar la región encontrada
                area = len(region_pixels)
                min_area = (height * width) * 0.0005  # 0.05% del área total (muy permisivo)
                max_area = (height * width) * 0.85    # 85% del área total

                if min_area < area < max_area:
                    regions.append({
                        'mask': region_mask,
                        'area': area,
                        'id': region_id,
                        'pixels': region_pixels
                    })
                    print(f"  Región {region_id}: {area} píxeles ({area/(height*width)*100:.2f}%)")
                    region_id += 1

    print(f"\n✓ Se encontraron {len(regions)} regiones")

    # Guardar visualización de las regiones detectadas
    if len(regions) > 0:
        region_viz = np.zeros((height, width, 3), dtype=np.uint8)
        colors_viz = [
            [255, 0, 0], [0, 255, 0], [0, 0, 255],
            [255, 255, 0], [255, 0, 255], [0, 255, 255],
            [128, 128, 0], [128, 0, 128], [0, 128, 128],
            [255, 128, 0], [255, 0, 128], [0, 255, 128]
        ]

        for i, region in enumerate(regions):
            color = colors_viz[i % len(colors_viz)]
            region_viz[region['mask']] = color

        region_viz[borders] = [0, 0, 0]  # Bordes en negro

        viz_img = Image.fromarray(region_viz)
        viz_img.save('debug_regions.png')
        print("✓ Regiones detectadas guardadas en 'debug_regions.png'")

    return regions


def find_adjacencies_from_borders(regions, borders):
    """
    Determina qué regiones son adyacentes verificando si comparten bordes
    """
    adjacencies = {i: set() for i in range(len(regions))}

    print("\nDetectando adyacencias...")

    # Para cada región, dilatar y verificar si toca otra región
    struct = ndimage.generate_binary_structure(2, 2)

    for i in range(len(regions)):
        mask_i = regions[i]['mask']
        # Dilatar la región más para detectar vecinos
        mask_i_dilated = ndimage.binary_dilation(mask_i, structure=struct, iterations=5)

        for j in range(i + 1, len(regions)):
            mask_j = regions[j]['mask']

            # Verificar si las regiones dilatadas se tocan
            intersection = np.logical_and(mask_i_dilated, mask_j)

            if np.sum(intersection) > 3:  # Al menos 3 píxeles de contacto
                adjacencies[i].add(j)
                adjacencies[j].add(i)

    # Convertir sets a listas y mostrar
    adjacencies = {k: list(v) for k, v in adjacencies.items()}

    print(f"\nResumen de adyacencias:")
    total_connections = sum(len(v) for v in adjacencies.values()) // 2
    print(f"  Total de conexiones: {total_connections}")

    for region_id, neighbors in adjacencies.items():
        if neighbors:
            print(f"  Región {region_id}: {len(neighbors)} vecino(s) -> {neighbors}")
        else:
            print(f"  Región {region_id}: sin vecinos (isla)")

    return adjacencies


def colorize_map_with_solution(img, regions, solution, borders):
    """
    Colorea el mapa según la solución del backtracking
    """
    # Convertir imagen a RGB
    if img.mode != 'RGB':
        img = img.convert('RGB')

    img_array = np.array(img)
    height, width = img_array.shape[:2]

    # Crear imagen coloreada
    colored_array = img_array.copy()

    # Definir colores
    color_map = {
        'red': (255, 100, 100),
        'blue': (100, 150, 255),
        'green': (100, 255, 150)
    }

    # Colorear cada región
    for region_id, color_name in solution.items():
        if region_id < len(regions):
            mask = regions[region_id]['mask']
            color = color_map[color_name]

            # Aplicar color
            for c in range(3):
                colored_array[:, :, c][mask] = color[c]

    # Resaltar los bordes en negro
    colored_array[borders] = [0, 0, 0]

    colored_img = Image.fromarray(colored_array)
    return colored_img


def plot_results(original_img, colored_img, borders_img, solution):
    """
    Muestra el proceso completo: original -> bordes -> coloreado
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))

    # Imagen original
    axes[0].imshow(original_img, cmap='gray')
    axes[0].set_title('1. Mapa Original', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Bordes detectados
    axes[1].imshow(borders_img, cmap='gray')
    axes[1].set_title('2. Bordes Detectados', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # Imagen coloreada
    axes[2].imshow(colored_img)
    axes[2].set_title('3. Mapa Coloreado (Backtracking)', fontsize=14, fontweight='bold')
    axes[2].axis('off')

    # Añadir leyenda
    legend_elements = [
        Patch(facecolor='#FF6464', edgecolor='black', label='Rojo', alpha=0.8),
        Patch(facecolor='#6496FF', edgecolor='black', label='Azul', alpha=0.8),
        Patch(facecolor='#64FF96', edgecolor='black', label='Verde', alpha=0.8)
    ]
    axes[2].legend(handles=legend_elements, loc='upper right', fontsize=11, framealpha=0.9)

    plt.tight_layout()
    plt.savefig('mapa_resultado_completo.png', dpi=300, bbox_inches='tight')
    print("\n✓ Resultado guardado como 'mapa_resultado_completo.png'")
    plt.show()


def main():
    print("="*70)
    print("COLOREO DE MAPA CON BACKTRACKING")
    print("Usando detección de bordes + flood fill + backtracking")
    print("="*70)

    # Paso 1: Detectar bordes
    print("\n" + "-"*70)
    print("PASO 1: Detectando bordes que delimitan las regiones")
    print("-"*70)

    img, borders, gray_array = detect_borders('mapa.png')

    # Paso 2: Identificar regiones con flood fill
    print("\n" + "-"*70)
    print("PASO 2: Identificando regiones con flood fill")
    print("-"*70)

    regions = flood_fill_regions(borders)

    if len(regions) == 0:
        print("\n❌ Error: No se detectaron regiones.")
        print("Revisa 'debug_borders.png' para ver los bordes detectados.")
        return

    # Paso 3: Encontrar adyacencias
    print("\n" + "-"*70)
    print("PASO 3: Determinando qué regiones son vecinas")
    print("-"*70)

    adjacencies = find_adjacencies_from_borders(regions, borders)

    # Paso 4: Resolver con backtracking
    print("\n" + "-"*70)
    print("PASO 4: Aplicando algoritmo de backtracking")
    print("-"*70)

    region_ids = list(range(len(regions)))
    map_coloring = MapColoring(region_ids, adjacencies)
    solution = map_coloring.solve()

    if solution:
        map_coloring.print_solution()

        # Estadísticas
        color_count = {}
        color_names = {'red': 'Rojo', 'blue': 'Azul', 'green': 'Verde'}
        for color in map_coloring.colors:
            count = list(solution.values()).count(color)
            color_count[color_names[color]] = count

        print("Distribución de colores:")
        for color, count in color_count.items():
            print(f"  {color}: {count} regiones")

        # Paso 5: Colorear el mapa
        print("\n" + "-"*70)
        print("PASO 5: Coloreando el mapa con la solución")
        print("-"*70)

        colored_img = colorize_map_with_solution(img, regions, solution, borders)

        # Mostrar resultados
        borders_img = Image.fromarray((borders * 255).astype(np.uint8))
        plot_results(img, colored_img, borders_img, solution)

        print("\n" + "="*70)
        print("✓ ¡PROCESO COMPLETADO EXITOSAMENTE!")
        print("="*70)

    else:
        print("\n❌ No se encontró una solución válida con 3 colores")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError:
        print("\n❌ Error: No se encontró el archivo 'mapa.png'")
        print("Asegúrate de que 'mapa.png' está en el mismo directorio que este script")
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        import traceback
        traceback.print_exc()