"""
Demostración de embeddings con Ollama (modelo nomic-embed-text).

Qué es un embedding
-------------------
Un embedding es una lista de números (un vector) que representa el significado de un texto
de forma que textos "parecidos" suelen tener vectores parecidos. No es magia: es el resultado
de entrenar una red para que comprima el texto en un espacio de muchas dimensiones (aquí,
768 números típicamente para modelos de este tipo).

De dónde salen los números
--------------------------
Este script llama a Ollama en tu máquina (http://localhost:11434). Tienes que tener Ollama
corriendo y el modelo instalado, por ejemplo:  ollama pull nomic-embed-text

Qué puedes hacer con vectores
-----------------------------
- Sumar y restar (como en NumPy): son operaciones elemento a elemento.
- Medir similitud con similitud coseno: mira si dos vectores apuntan en direcciones parecidas,
  sin dar tanto peso a qué tan "largos" sean (a diferencia de la distancia euclídea pura).
- Combinar como en word2vec (rey - hombre + mujer ≈ reina): a veces funciona en modelos
  de palabra; en modelos de frase como Nomic el resultado es más experimental.

Limitaciones
------------
Los modelos de embedding para búsqueda (retrieval) no garantizan que la aritmética lineal
(restar y sumar) tenga interpretación humana clara. Sirve para aprender y jugar, pero los
rankings pueden sorprender.
"""

import requests
import numpy as np


def embedding(texto: str) -> np.ndarray:
    """
    Pide a Ollama el vector de embedding del texto y lo devuelve como array de NumPy.

    Parámetros
    ----------
    texto : str
        Cualquier cadena. El modelo fue entrenado con frases; una sola palabra también vale.

    Qué hace por dentro
    -------------------
    1. Envía un POST al endpoint /api/embeddings (API de Ollama).
    2. El cuerpo JSON dice qué modelo usar y el "prompt" a embedir.
    3. La respuesta JSON incluye una clave "embedding": lista de floats.
    4. La convertimos a np.array para poder sumar, restar y usar linalg con comodidad.

    Errores
    -------
    Si Ollama no está levantado, el modelo no existe o hay un fallo HTTP, raise_for_status()
    lanzará una excepción con un mensaje más claro que si solo hiciéramos res.json() a ciegas.
    """
    res = requests.post(
        "http://localhost:11434/api/embeddings",
        json={
            "model": "nomic-embed-text",
            "prompt": texto,
        },
    )
    res.raise_for_status()
    data = res.json()
    vec = np.array(data["embedding"], dtype=np.float64)
    return vec


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    """
    Similitud coseno entre dos vectores (mismo tamaño).

    Fórmula
    -------
        cos(θ) = (a · b) / (||a|| * ||b||)

    Interpretación
    --------------
    - Devuelve un número entre -1 y 1 (para vectores reales típicos en embeddings suele ser ≥ 0).
    - 1  → mismas direcciones (muy alineados).
    - 0  → ortogonales (sin correlación lineal en ese sentido).
    - Valores intermedios → "algo de parecido" en el espacio del modelo.

    Por qué no solo producto punto
    ------------------------------
    Si un vector es el doble de largo que otro pero apunta igual, el producto punto cambia;
    el coseno divide por las normas y mide solo el ángulo (la dirección relativa).
    """
    a = np.asarray(a)
    b = np.asarray(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return float("nan")
    return float(np.dot(a, b) / denom)


def normalize(v: np.ndarray) -> np.ndarray:
    """
    Devuelve un vector con la misma dirección que v pero longitud (norma L2) igual a 1.

    Norma L2
    --------
    ||v|| = sqrt(v1² + v2² + ... + vn²)

    Después:  v_unitario = v / ||v||

    Para qué sirve
    --------------
    - Comparar direcciones sin la magnitud original.
    - Si dos vectores están normalizados, su producto punto es igual a su similitud coseno.

    Caso borde
    ----------
    Si el vector es todo ceros (norma 0), devolvemos el vector sin cambiar para no dividir por cero.
    """
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def rank_by_cos_sim(vec: np.ndarray, textos: list[str]) -> list[tuple[str, float]]:
    """
    Para cada texto en `textos`, calcula su embedding y la similitud coseno con `vec`.

    Devuelve
    --------
    Lista de pares (texto, similitud), ordenada de mayor similitud a menor.

    Coste
    -----
    Una llamada a la API por cada string en `textos`. Si la lista es larga, tarda más.

    Uso típico
    ----------
    Construyes un vector "compuesto" (por ejemplo restas y sumas) y quieres ver qué frase
    candidata queda más cerca en el espacio del modelo.
    """
    v = np.asarray(vec)
    scored: list[tuple[str, float]] = []
    for t in textos:
        et = embedding(t)
        scored.append((t, cos_sim(v, et)))
    scored.sort(key=lambda x: -x[1])
    return scored


def analogy_vector(a: str, b: str, c: str) -> np.ndarray:
    """
    Patrón clásico de analogías en word2vec:  vector ≈ embed(b) - embed(a) + embed(c).

    Lectura simbólica (no siempre literal en el modelo)
    ---------------------------------------------------
    Se suele leer como: "parte de a, aplica el cambio que lleva de a a b, pero aplicado a c".
    Ejemplo histórico: a=man, b=king, c=woman → vector cercano a queen.

    Aquí hacemos tres llamadas a embedding() y aritmética en NumPy.
    """
    return embedding(b) - embedding(a) + embedding(c)


def _print_vec_stats(nombre: str, v: np.ndarray) -> None:
    """Imprime forma, norma L2 y unos pocos valores para no llenar la pantalla."""
    v = np.asarray(v)
    print(f"  {nombre}:")
    print(f"    forma (shape): {v.shape}  →  {v.size} dimensiones")
    print(f"    norma L2 ||v||: {np.linalg.norm(v):.6f}")
    print(f"    primeros 5 valores: {v[:5]}")


if __name__ == "__main__":
    print("=" * 72)
    print("BLOQUE 1: embeddings de 'sí' y 'no' y similitud entre ambos")
    print("=" * 72)
    print(
        "Si los vectores son parecidos, el coseno será alto. "
        "'sí' y 'no' están relacionados (respuesta corta, opinión) pero son opuestos "
        "semánticamente; el modelo puede no separarlos tanto como esperarías.\n"
    )

    e_si = embedding("sí")
    e_no = embedding("no")
    _print_vec_stats("embedding('sí')", e_si)
    _print_vec_stats("embedding('no')", e_no)

    sim = cos_sim(e_si, e_no)
    print(f"\n  similitud coseno entre 'sí' y 'no': {sim:.6f}")
    print("    (1 = misma dirección; valores más bajos = menos alineados)\n")

    print("=" * 72)
    print("BLOQUE 2: resta de vectores  diff = e_si - e_no")
    print("=" * 72)
    print(
        "La resta es elemento a elemento: diff[i] = e_si[i] - e_no[i].\n"
        "Interpretación: un vector que apunta 'desde no hacia sí' en el espacio del modelo "
        "(metáfora útil, no una regla matemática rigurosa del significado).\n"
    )

    diff = e_si - e_no
    _print_vec_stats("diff = sí - no", diff)

    c_diff_si = cos_sim(diff, e_si)
    c_diff_no = cos_sim(diff, e_no)
    print(f"\n  cos_sim(diff, embedding('sí')): {c_diff_si:.6f}")
    print(f"  cos_sim(diff, embedding('no')): {c_diff_no:.6f}")
    print(
        "\n  Si diff estuviera perfectamente alineado con 'sí', el primer valor sería 1. "
        "Si apuntara exactamente al opuesto de 'no', el segundo podría ser muy negativo. "
        "Los números reales dependen del modelo.\n"
    )

    print("=" * 72)
    print("BLOQUE 3: analogía vectorial y ranking de candidatos")
    print("=" * 72)
    print(
        "Calculamos v = embed(feliz) - embed(triste) + embed(enfadado).\n"
        "Luego pedimos embedding de varias frases candidatas y ordenamos por similitud coseno "
        "con v. Lo que 'gana' es la frase cuyo vector forma el ángulo más pequeño con v "
        "(en el sentido del coseno).\n"
    )

    candidatos = [
        "correcto",
        "incorrecto",
        "tal vez",
        "definitivamente no",
        "por supuesto",
    ]
    v = analogy_vector("triste", "feliz", "enfadado")
    _print_vec_stats(
        "v = analogy_vector('triste', 'feliz', 'enfadado') = feliz - triste + enfadado",
        v,
    )

    print("\n  Candidatos a comparar (cada uno implica una llamada a Ollama):")
    for c in candidatos:
        print(f"    - {c!r}")

    ranked = rank_by_cos_sim(v, candidatos)
    print("\n  Ranking (mayor similitud coseno con v arriba):")
    for i, (texto, s) in enumerate(ranked, start=1):
        print(f"    {i}. {s:.4f}  {texto!r}")

    print(
        "\n  Ojo: el primero no tiene por qué ser 'lo que un humano espera'. "
        "El modelo no fue entrenado para analogías; fue entrenado para representar texto "
        "en un espacio útil para tareas como búsqueda semántica.\n"
    )

    print("=" * 72)
    print("BLOQUE 4: normalizar el vector compuesto (recordatorio)")
    print("=" * 72)
    vu = normalize(v)
    _print_vec_stats("normalize(v)", vu)
    print(
        "\n  cos_sim es invariante a escalar el primer argumento por un positivo: "
        "multiplicar v por una constante no cambia el coseno con otro vector. "
        "Por eso rank_by_cos_sim(v, ...) y rank_by_cos_sim(normalize(v), ...) "
        "dan el mismo orden (y mismos cosenos) frente a embeddings de texto.\n"
    )
    print("(Fin de la demostración verbosa.)")
