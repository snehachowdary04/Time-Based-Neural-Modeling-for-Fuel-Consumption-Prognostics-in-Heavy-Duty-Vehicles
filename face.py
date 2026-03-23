import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import tkinter as tk
from tkinter import filedialog, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class FuelConsumptionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fuel Consumption Prediction System")
        self.root.geometry("950x720")
        self.root.configure(bg="#f4f6f7")

        self.dataset = None
        self.model = None
        self.scaler = StandardScaler()

        self.create_widgets()

    # ---------------- GUI ---------------- #
    def create_widgets(self):
        title = tk.Label(self.root,
                         text="Fuel Consumption Prediction using ANN",
                         font=("Helvetica", 18, "bold"),
                         bg="#2c3e50",
                         fg="white",
                         pady=15)
        title.pack(fill="x")

        frame = tk.Frame(self.root, bg="#f4f6f7")
        frame.pack(pady=20)

        def style(btn, color):
            btn.configure(bg=color, fg="white",
                          font=("Helvetica", 11, "bold"),
                          width=20, height=2,
                          bd=0, activebackground="#1b2631")

        self.btn1 = tk.Button(frame, text="Browse Dataset",
                              command=self.upload_dataset)
        self.btn1.grid(row=0, column=0, padx=10, pady=10)
        style(self.btn1, "#3498db")

        self.btn2 = tk.Button(frame, text="Generate Model",
                              command=self.generate_model)
        self.btn2.grid(row=0, column=1, padx=10, pady=10)
        style(self.btn2, "#2ecc71")

        self.btn3 = tk.Button(frame, text="Run ANN",
                              command=self.run_ann)
        self.btn3.grid(row=1, column=0, padx=10, pady=10)
        style(self.btn3, "#e74c3c")

        self.btn4 = tk.Button(frame, text="Show IEEE Graphs",
                              command=self.show_graphs)
        self.btn4.grid(row=1, column=1, padx=10, pady=10)
        style(self.btn4, "#9b59b6")

        self.btn5 = tk.Button(frame, text="Exit",
                              command=self.root.quit)
        self.btn5.grid(row=2, column=0, columnspan=2, pady=10)
        style(self.btn5, "#34495e")

        self.text = tk.Text(self.root,
                            font=("Consolas", 11),
                            bg="white",
                            fg="#2c3e50",
                            bd=2,
                            relief="ridge")
        self.text.pack(fill="both", expand=True, padx=20, pady=20)

    def log(self, msg):
        self.text.insert("end", msg + "\n")
        self.text.see("end")

    # ---------------- LOAD DATASET ---------------- #
    def upload_dataset(self):
        file = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not file:
            return

        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()

        # Clean text columns
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].astype(str).str.strip()

        # Convert text → numeric automatically
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype("category").cat.codes

        df = df.apply(pd.to_numeric, errors="ignore")

        self.dataset = df
        self.log("Dataset Loaded Successfully")
        self.log(str(df.head()))

    # ---------------- GENERATE MODEL ---------------- #
    def generate_model(self):
        if self.dataset is None:
            messagebox.showwarning("Warning", "Load dataset first")
            return

        df = self.dataset.dropna()
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)

        self.log("Model Generated Successfully")

    # ---------------- RUN ANN ---------------- #
    def run_ann(self):
        if self.X_train is None:
            messagebox.showwarning("Warning", "Generate model first")
            return

        self.model = MLPRegressor(hidden_layer_sizes=(64,32,16),
                                  max_iter=1000,
                                  random_state=42)

        self.model.fit(self.X_train, self.y_train)
        pred = self.model.predict(self.X_test)

        mse = mean_squared_error(self.y_test, pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(self.y_test, pred)

        self.log("ANN Training Completed")
        self.log(f"MSE: {mse:.4f}")
        self.log(f"RMSE: {rmse:.4f}")
        self.log(f"R2 Score: {r2:.4f}")

    # ---------------- IEEE GRAPHS ---------------- #
    def show_graphs(self):
        if self.dataset is None:
            messagebox.showwarning("Warning", "Load dataset first")
            return

        df = self.dataset.copy()
        num = df.select_dtypes(include=np.number)

        if num.shape[1] == 0:
            messagebox.showerror("Error", "No numeric columns to plot")
            return

        win = tk.Toplevel(self.root)
        win.title("IEEE Fuel Behaviour Graphs")

        fig, axes = plt.subplots(3,2, figsize=(12,12))
        fig.suptitle("Fuel Consumption Behaviour Analysis", fontsize=16)

        cols = num.columns

        # Speed
        num[cols[0]].plot(kind="hist", bins=20, ax=axes[0,0], color="#3498db")
        axes[0,0].set_title("Vehicle Speed Distribution")

        # Acceleration
        if len(cols) > 1:
            num[cols[1]].plot(kind="hist", bins=20, ax=axes[0,1], color="#e67e22")
            axes[0,1].set_title("Acceleration Distribution")

        # Engine load
        if len(cols) > 2:
            num[cols[2]].plot(kind="hist", bins=20, ax=axes[1,0], color="#2ecc71")
            axes[1,0].set_title("Engine Load Distribution")

        # Throttle
        if len(cols) > 3:
            num[cols[3]].plot(kind="hist", bins=20, ax=axes[1,1], color="#9b59b6")
            axes[1,1].set_title("Throttle Usage Distribution")

        # Idle vs Non-idle (assume first column)
        axes[2,0].bar(["Non-Idle","Idle"],
                      [len(num[num[cols[0]]>0]), len(num[num[cols[0]]==0])],
                      color=["#1abc9c","#e74c3c"])
        axes[2,0].set_title("Idle vs Non-Idle Operation")

        # Fuel usage (last column)
        num[cols[-1]].plot(kind="hist", bins=20, ax=axes[2,1], color="#34495e")
        axes[2,1].set_title("Fuel Usage Distribution")

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)


if __name__ == "__main__":
    root = tk.Tk()
    app = FuelConsumptionApp(root)
    root.mainloop()