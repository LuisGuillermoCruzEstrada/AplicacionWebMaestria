from flask import Flask, render_template, request, flash
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')  # Usar backend no interactivo
import matplotlib.pyplot as plt
import numpy as np

app = Flask(__name__)
#app.secret_key = "secret_key"
app.config['SECRET_KEY'] = 'secret_key'

max_length = 1256 

amino_acids_dict = {'-': 0,
 '2': 1,
 'A': 2,
 'B': 3,
 'C': 4,
 'D': 5,
 'E': 6,
 'F': 7,
 'G': 8,
 'H': 9,
 'I': 10,
 'K': 11,
 'L': 12,
 'M': 13,
 'N': 14,
 'P': 15,
 'Q': 16,
 'R': 17,
 'S': 18,
 'T': 19,
 'V': 20,
 'W': 21,
 'X': 22,
 'Y': 23,
 'Z': 24,
 'a': 25,
 'c': 26,
 'f': 27,
 'h': 28,
 'i': 29,
 'k': 30,
 'l': 31,
 'p': 32,
 'r': 33,
 's': 34,
 'v': 35,
 'w': 36,
 'x': 37,
 'y': 38}

# ==============================================
# 2. Definir la red neuronal
# ==============================================
class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(1, 20)  # Capa de entrada a oculta
        self.fc2 = nn.Linear(20, 1)  # Capa oculta a salida

    def forward(self, x):
        x = torch.tanh(self.fc1(x))  # Función de activación tanh
        x = self.fc2(x)  # Salida de la red
        return x

# ==============================================
# 3. Método de Lagaris: Solución propuesta
# ==============================================
def lagaris_solution(t, model, P0):
    return P0 + t * model(t)  # Forzar la condición inicial P(0) = P0

# ==============================================
# 4. Definir la ecuación diferencial (EDO)
# ==============================================
def differential_equation(P, t, k):
    dPdt = torch.autograd.grad(P, t, grad_outputs=torch.ones_like(P), create_graph=True)[0]
    return dPdt - k * P  # Ecuación diferencial: dP/dt - kP = 0

# ==============================================
# 5. Función de pérdida
# ==============================================
def loss_function(t, model, P0, k):
    P = lagaris_solution(t, model, P0)  # Solución propuesta con el método de Lagaris
    ode_loss = differential_equation(P, t, k)  # Evaluar la EDO
    return torch.mean(ode_loss**2)  # Pérdida: error cuadrático medio

# ==============================================
# 9. Solución analítica (para comparación)
# ==============================================
def analytical_solution(t, P0, k):
    return P0 * np.exp(k * t)

@app.route('/form_pinns', methods=['GET', 'POST'])
def form_pinns():
     # handle the POST request
    if request.method == 'POST':
        P0 = float(request.form.get('P0'))
        k = float(request.form.get('k'))
        t_min = float(request.form.get('t_min'))
        t_max = float(request.form.get('t_max'))
        epochs = int(request.form.get('epochs'))
    print(P0, k, t_min, t_max, epochs)
    # ==============================================
    # 1. Parámetros ajustables
    # ==============================================
    #P0 = 100.0  # Población inicial
    #k = 0.1     # Tasa de crecimiento
    #t_min = 0   # Tiempo inicial
    #t_max = 10  # Tiempo final
    #epochs = 5000  # Número de épocas de entrenamiento
    # ==============================================
    # 6. Datos de entrenamiento
    # ==============================================
    t_data = torch.linspace(t_min, t_max, 100).view(-1, 1).requires_grad_(True)  # Puntos en el dominio [t_min, t_max]

    # ==============================================
    # 7. Modelo y optimizador
    # ==============================================
    model = NeuralNetwork()  # Crear una instancia de la red
    optimizer = optim.Adam(model.parameters(), lr=0.01)  # Optimizador Adam

    # ==============================================
    # 8. Entrenamiento
    # ==============================================
    loss_history = []  # Para almacenar la pérdida en cada época

    for epoch in range(epochs):
        optimizer.zero_grad()  # Reiniciar gradientes
        loss = loss_function(t_data, model, P0, k)  # Calcular la pérdida
        loss.backward()  # Retropropagación
        optimizer.step()  # Actualizar parámetros

        loss_history.append(loss.item())  # Guardar la pérdida

        if epoch % 500 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item()}')

    t_test_np = np.linspace(t_min, t_max, 100)  # Puntos para evaluar la solución analítica
    P_analytical = analytical_solution(t_test_np, P0, k)  # Evaluar la solución analítica

    # ==============================================
    # 10. Evaluar la solución de la red neuronal
    # ==============================================
    t_test = torch.linspace(t_min, t_max, 100).view(-1, 1)  # Puntos para evaluar la red
    P_test = lagaris_solution(t_test, model, P0).detach().numpy()  # Solución de la red con Lagaris

    # ==============================================
    # 11. Calcular el error absoluto
    # ==============================================
    error_absoluto = np.abs(P_analytical - P_test.flatten())

    # ==============================================
    # 12. Guardar gráficas
    # ==============================================
    plt.figure(figsize=(15, 5))

    # Gráfica 1: Comparación entre la solución de la red y la solución analítica
    plt.subplot(1, 3, 1)
    plt.plot(t_test_np, P_analytical, label="Solución analítica", color="blue", linewidth=2)
    plt.plot(t_test_np, P_test, label="Solución de la red", color="red", linestyle="--", linewidth=2)
    plt.xlabel("Tiempo (t)")
    plt.ylabel("Población (P)")
    plt.title("Comparación de soluciones")
    plt.legend()
    plt.grid()

    # Gráfica 2: Pérdida vs Épocas
    plt.subplot(1, 3, 2)
    plt.plot(loss_history, label="Pérdida", color="green")
    plt.xlabel("Época")
    plt.ylabel("Pérdida")
    plt.title("Pérdida vs Épocas")
    plt.legend()
    plt.grid()

    # Gráfica 3: Error absoluto entre la solución analítica y la red
    plt.subplot(1, 3, 3)
    plt.plot(t_test_np, error_absoluto, label="Error absoluto", color="purple", linewidth=2)
    plt.xlabel("Tiempo (t)")
    plt.ylabel("Error absoluto")
    plt.title("Error absoluto")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.savefig("static/img/pinns.png")  # Guardar las gráficas en un archivo PNG
    print("Gráficas guardadas como 'pinns.png'")

    return render_template("pinns_results.html")


#Función para codificar secuencias con one-hot encoding
def one_hot_encode_sequence(sequence, max_length, char_dict):
    encoded = np.zeros((max_length, len(char_dict)), dtype=np.float32)
    for i, char in enumerate(sequence[:max_length]):
        if char in char_dict:
            encoded[i, char_dict[char]] = 1.0
    return encoded

def predict_antibacterial(sequence, max_length, char_dict):
    model_path = "models/modelo_cnn_antimicrobiano_300+.h5"
    model = tf.keras.models.load_model(model_path)
    sequence_encoded = one_hot_encode_sequence(sequence, max_length, char_dict)
    sequence_encoded = np.expand_dims(sequence_encoded, axis=0)
    prediction = model.predict(sequence_encoded)[0, 0]
    if prediction > 0.5:
        return prediction, "Antibacterial" 
    else:
        return prediction, "Otros"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/index.html")
def index1():
    return render_template("index.html")

@app.route("/tools.html")
def post():
    return render_template("tools.html")

@app.route("/contact.html")
def contact():
    return render_template("contact.html")

@app.route("/about.html")
def about():
    return render_template("about.html")

@app.route("/peptides_tool.html")
def peptides_tool():
    return render_template("peptides_tool.html")

@app.route("/pinns_tool.html")
def pinns_tool():
    return render_template("pinns_tool.html")

@app.route("/post_peptides.html")
def post_peptides():
    return render_template("post_peptides.html")

@app.route("/post_PINNS.html")
def post_PINNS():
    return render_template("post_PINNS.html")

# allow both GET and POST requests
@app.route('/form_peptides', methods=['GET', 'POST'])
def form_peptides():
    # handle the POST request
    if request.method == 'POST':
        sequence = request.form.get('sequence')
        if sequence == "":
            message = "Null sequence, try again!"
            flash(message)
            return render_template("peptides_tool.html")
        else:
            resultado = predict_antibacterial(sequence, max_length, amino_acids_dict)
            print(f"The sequence {sequence} was classified as: {resultado}")

            valor = resultado[0]*100

            if resultado[1] != "Otros":
                message = "The sequence has a {} percent of being an {}".format(round(valor, 2), resultado[1])
            else:
                message = "The sequence is not a candidate to be Antibacterial"
            flash(message)

            return render_template("peptides_tool.html")

    # otherwise handle the GET request
    return render_template("peptides_tool.html")


if __name__=="__main__":
    app.run(host="0.0.0.0", port="4001", debug=True)    
