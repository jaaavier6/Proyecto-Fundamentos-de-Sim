import numpy as np
from experimento_optimizacion import simular_replicas, esperanzas_llegadas
from config import CONFIGURACION_BASE

class ModeloGimnasio:
    def __init__(self,x=CONFIGURACION_BASE,nc=100):
        self.x = x
        self.nc = nc
        self.metricas = ["costo_operacional_total", "insatisfaccion_promedio", "utilizacion_entrenadores"]
        self.controles = ["llegadas_E", "llegadas_X", "llegadas_F", "llegadas_I", "control_fallas", "control_asistencia", "control_duracion_con_pt", "control_duracion_sin_pt"]
        self.esperanzas = np.array([esperanzas_llegadas["E"], esperanzas_llegadas["X"], esperanzas_llegadas["F"], esperanzas_llegadas["I"], 0, 0, 0, 0])
        self.resultados = {}
        self.coeficientes = {}

    def set_configuracion(self,x):
        self.x = x

    def calcular_coeficientes_multiples(self,X,Y):
        matriz_cov = np.cov(np.column_stack((Y,X)),rowvar=False)
        matriz_controles = matriz_cov[:-1,:-1]
        covarianzas = matriz_cov[:-1,-1]
        coeficientes = np.linalg.solve(matriz_controles,-covarianzas)
        return coeficientes

    def aplicar_control_multiple(self,X,Y,esperanzas,coeficientes):
        X_control = X.copy()
        for j in range(len(coeficientes)):
            X_control += coeficientes[j] * (Y[:,j]-esperanzas[j])
        return X_control
    
    def calibrar(self,seed):
        datos_piloto = simular_replicas(self.nc,seed,CONFIGURACION_BASE)
        Y_piloto = datos_piloto[self.controles].to_numpy()
        for metrica in self.metricas:
            X_piloto = datos_piloto[metrica].to_numpy()
            self.coeficientes[metrica] = self.calcular_coeficientes_multiples(X_piloto,Y_piloto)

    def simular(self,n,seed,debug=False):
        if not self.coeficientes:
            raise ValueError("Primero se deben estimar los coeficientes de control")
        datos = simular_replicas(n,seed,self.x)
        Y = datos[self.controles].to_numpy()
        self.resultados = {}
        for metrica in self.metricas:
            X = datos[metrica].to_numpy()
            self.resultados[metrica] = self.aplicar_control_multiple(X,Y,self.esperanzas,self.coeficientes[metrica])
        if debug:
            print("Configuracion:",self.x)
            print("Costo:",self.get_f_hat())
            print("Insatisfaccion:",self.get_d_hat())
            print("Utilizacion:",self.get_rho_hat())

    def get_f_hat(self):
        return np.mean(self.resultados["costo_operacional_total"])

    def get_d_hat(self):
        return np.mean(self.resultados["insatisfaccion_promedio"])

    def get_rho_hat(self):
        return np.mean(self.resultados["utilizacion_entrenadores"])