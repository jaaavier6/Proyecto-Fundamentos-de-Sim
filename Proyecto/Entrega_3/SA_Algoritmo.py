import numpy as np

class SimulatedAnneling():
    def __init__(self,temp=20000,max_iter=100,L=20,debug=False):
        #parametros de SA
        self.temp = temp
        self.max_iter = max_iter
        self.L = L
        self.debug = debug
        #diccionarios para las soluciones
        self.A = {}
        self.C = {}
        self.D = {}
        #problema
        self.dominio = []
        self.modelo = None
        self.d_base = None
        #soluciones
        self.x_estrella = []
        self.f_hat_x_estrella = []
        self.f_hat_sort = {}
        self.jornadas_totales = 0

    def set_problema(self,modelo,dominio,d_base):
        self.modelo = modelo
        self.dominio = dominio
        self.d_base = d_base

    def optimizar(self,x0,seed=0,seed_sim=100000):

        self.rng = np.random.default_rng(seed=seed)
        self.A = {}
        self.C = {}
        self.D = {}
        self.x_estrella = []
        self.f_hat_x_estrella = []
        self.jornadas_totales = 0
        self.seed_sim = seed_sim
        self.x0 = x0
        x = x0
        for k in range(self.max_iter):

            z = self.obtener_nuevo_vecino(x)

            f_hat_x,f_hat_z,d_hat_x,d_hat_z = self.__simular_guardar(x,z)

            if self.__acepto_nueva_solucion(f_hat_x,f_hat_z,self.d_base if x == self.x0 else d_hat_x,self.d_base if z == self.x0 else d_hat_z):
                x = z

            self.__actualizar_mejor_solucion()
            if self.debug:
                print(f"Iteracion {k+1}: x = {x}, mejor costo = {self.f_hat_x_estrella[-1]:.2f}")
        self.__ordenar_resultados_finales()

    def obtener_nuevo_vecino(self,x):
        vecindad = self.__vecindario_x_local(x)
        indice = self.rng.choice(len(vecindad))
        return vecindad[indice]

    def __vecindario_x_local(self,x):
        vecindad = []
        for i in range(len(x)):
            for valor in self.dominio[i]:
                if valor != x[i]:
                    vecino = list(x)
                    vecino[i] = valor
                    vecindad.append(tuple(vecino))
        return vecindad

    def __simular_guardar(self,x,z):
        f_hat = {}
        d_hat = {}
        for sol in [x,z]:
            self.modelo.set_configuracion(sol)
            self.modelo.simular(n=self.L,seed=self.seed_sim,debug=False)
            self.seed_sim += self.L+self.modelo.nc
            self.jornadas_totales += self.L+self.modelo.nc
            f_hat[sol] = self.modelo.get_f_hat()
            d_hat[sol] = self.modelo.get_d_hat()
            if sol in self.A:
                self.A[sol] += f_hat[sol]*self.L
                self.D[sol] += d_hat[sol]*self.L
                self.C[sol] += self.L
            else:
                self.A[sol] = f_hat[sol]*self.L
                self.D[sol] = d_hat[sol]*self.L
                self.C[sol] = self.L
        return f_hat[x],f_hat[z],d_hat[x],d_hat[z]

    def __acepto_nueva_solucion(self,f_hat_x,f_hat_z,d_hat_x,d_hat_z):
        if d_hat_z > self.d_base:
            return False
        if d_hat_x > self.d_base:
            return True
        diff = np.max([f_hat_z-f_hat_x,0])
        g = np.exp(-diff/self.temp)
        u = self.rng.random()
        return u < g

    def __actualizar_mejor_solucion(self):
        division = {k: self.A[k]/self.C[k] for k in self.A if self.D[k]/self.C[k] <= self.d_base or k == self.x0}
        x_min = min(division,key=division.get)
        self.x_estrella.append(x_min)
        self.f_hat_x_estrella.append(division[x_min])

    def __ordenar_resultados_finales(self):
        f_hat = {k: self.A[k]/self.C[k] for k in self.A if self.D[k]/self.C[k] <= self.d_base or k == self.x0}
        self.f_hat_sort = dict(sorted(f_hat.items(),key=lambda item: item[1]))

    def print_resultado(self):
        print("\n=== Resultados ordenados por costo ===")
        for k in self.f_hat_sort:
            print(f"Configuracion {k}: Costo = {self.f_hat_sort[k]:.2f}, Insatisfaccion = {self.D[k]/self.C[k]:.5f}, Observaciones = {self.C[k]}")
        print("Configuraciones distintas:",len(self.A))
        print("Evaluaciones:",2*self.max_iter)
        print("Jornadas simuladas:",self.jornadas_totales)

    def get_mejores(self,n):
        lista = [key for key in self.f_hat_sort if key != self.x0]
        return lista[:n]