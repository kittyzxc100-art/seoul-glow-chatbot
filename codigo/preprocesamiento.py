"""
preprocesamiento.py

Pipeline de preprocesamiento de texto para el clasificador de intenciones
(Avance de proyecto 2). Aplica las 4 tecnicas que pide la rubrica:

    1. Tokenizacion
    2. Normalizacion (minusculas + quitar acentos + quitar signos)
    3. Eliminacion de stopwords
    4. Lematizacion o stemming

Misma decision que en el Avance de proyecto 1: usamos
`nltk.tokenize.RegexpTokenizer` y `nltk.stem.SnowballStemmer` porque son
puramente algoritmicos (no requieren descargar un corpus la primera vez).
En este entorno de desarrollo, descargar los paquetes `punkt_tab` o
`stopwords` de NLTK sigue bloqueado por las protecciones de red del
sandbox (el mismo error documentado en el Avance 1:
`Security Violation [pathsec.urlopen]: refusing a proxied fetch`), asi que
la lista de stopwords en espaniol se define a mano. La logica de fondo
(tokenizar -> normalizar -> quitar stopwords -> raiz de cada palabra) es la
misma que ve NLTK con sus herramientas estandar.
"""

import unicodedata

from nltk.tokenize import RegexpTokenizer
from nltk.stem import SnowballStemmer

_tokenizer = RegexpTokenizer(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ]+")
_stemmer = SnowballStemmer("spanish")

# Lista de stopwords en espaniol (definida a mano por la razon explicada
# arriba). Cubre articulos, preposiciones, pronombres y conectores comunes.
STOPWORDS_ES = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuando", "de", "del", "desde", "donde", "durante",
    "e", "el", "ella", "ellas", "ellos", "en", "entre", "era", "erais",
    "eran", "eras", "eres", "es", "esa", "esas", "ese", "eso", "esos",
    "esta", "estaba", "estaban", "estado", "estamos", "estan", "estar",
    "este", "esto", "estos", "fue", "fueron", "fui", "fuimos", "ha", "han",
    "has", "hasta", "hay", "la", "las", "le", "les", "lo", "los", "mas",
    "me", "mi", "mis", "mucho", "muchos", "muy", "nada", "ni", "no", "nos",
    "nosotras", "nosotros", "nuestra", "nuestras", "nuestro", "nuestros",
    "o", "os", "otra", "otras", "otro", "otros", "para", "pero", "poco",
    "por", "porque", "que", "quien", "se", "ser", "si", "sin", "sobre",
    "sois", "somos", "son", "soy", "su", "sus", "te", "tenemos", "tener",
    "teneis", "tengo", "ti", "tu", "tus", "un", "una", "uno", "unos", "y",
    "ya", "yo",
}


def quitar_acentos(texto):
    """Normaliza caracteres Unicode y quita acentos/diacriticos."""
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalizar(texto):
    """Paso 2: minusculas + quitar acentos."""
    return quitar_acentos(texto.lower())


def tokenizar(texto):
    """Paso 1: tokenizacion (solo letras, se descartan numeros y signos
    sueltos; los numeros de pedido se extraen aparte con regex en la
    capa de entidades, igual que en el Avance 1)."""
    return _tokenizer.tokenize(texto)


def quitar_stopwords(tokens):
    """Paso 3: eliminacion de stopwords."""
    return [t for t in tokens if t not in STOPWORDS_ES]


def stemizar(tokens):
    """Paso 4: lematizacion o stemming (usamos stemming, SnowballStemmer)."""
    return [_stemmer.stem(t) for t in tokens]


def preprocesar(texto, como_texto=True):
    """Corre el pipeline completo: tokenizar -> normalizar -> quitar
    stopwords -> stemming.

    Si como_texto=True regresa un string (raices separadas por espacio),
    listo para alimentar a un vectorizador TF-IDF/BoW. Si es False regresa
    la lista de raices (usada por el motor de reglas del chatbot, igual
    que en el Avance 1).
    """
    texto_norm = normalizar(texto)
    tokens = tokenizar(texto_norm)
    tokens = quitar_stopwords(tokens)
    raices = stemizar(tokens)
    return " ".join(raices) if como_texto else raices


if __name__ == "__main__":
    ejemplos = [
        "Hola! Que rutina me recomiendan para piel grasa?",
        "Cuanto cuesta el serum de Niacinamida?",
        "Quiero cancelar mi pedido 482913",
    ]
    for e in ejemplos:
        print(f"{e!r}")
        print("  tokens:   ", tokenizar(normalizar(e)))
        print("  sin stop: ", quitar_stopwords(tokenizar(normalizar(e))))
        print("  raices:   ", preprocesar(e))
        print()
