import time
import nbformat
from nbclient import NotebookClient

path = "/home/claude/proyecto2/repo/Avance2_SeoulGlow_IrisBringas.ipynb"
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": "/home/claude/proyecto2/repo"}})

t0 = time.time()
client.execute()
print(f"Ejecucion completa en {time.time()-t0:.1f}s")
nbformat.write(nb, path)
print("Notebook guardado con outputs reales.")
