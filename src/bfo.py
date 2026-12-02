import time
import numpy as np


class OptimizadorBFO:
    """Implementación propia de Bacterial Foraging Optimization (Passino, 2002)
    para minimizar f(theta) = 100 - chrF_val(theta) en parámetros de decodificación."""

    def __init__(
        self,
        limites: dict[str, tuple[float, float]],
        funcion_objetivo,
        S: int = 6,
        Nc: int = 3,
        Ns: int = 2,
        Nre: int = 2,
        Ned: int = 2,
        Ped: float = 0.25,
        C: float = 0.18,
        d_attract: float = 0.05,
        w_attract: float = 0.2,
        h_repellant: float = 0.05,
        w_repellant: float = 10.0,
    ):
        if S % 2 != 0:
            raise ValueError("El tamaño de población S debe ser par para la reproducción.")

        self.nombres_params = list(limites.keys())
        self.lb = np.array([limites[k][0] for k in self.nombres_params], dtype=float)
        self.ub = np.array([limites[k][1] for k in self.nombres_params], dtype=float)
        self.dim = len(self.nombres_params)
        self.funcion_objetivo = funcion_objetivo

        # Parámetros de control de BFO
        self.S = S
        self.Sr = S // 2
        self.Nc = Nc
        self.Ns = Ns
        self.Nre = Nre
        self.Ned = Ned
        self.Ped = Ped
        self.C = C

        # Parámetros de enjambre (interacción célula-célula J_cc)
        self.d_attract = d_attract
        self.w_attract = w_attract
        self.h_repellant = h_repellant
        self.w_repellant = w_repellant

    def decodificar(self, u: np.ndarray) -> dict:
        """Mapea un vector normalizado u en [0, 1]^p a parámetros reales del traductor."""
        u_clip = np.clip(u, 0.0, 1.0)
        valores = self.lb + u_clip * (self.ub - self.lb)
        params = {}
        for nombre, val in zip(self.nombres_params, valores):
            if nombre == "num_beams":
                params[nombre] = int(np.clip(round(val), int(self.lb[0]), int(self.ub[0])))
            else:
                params[nombre] = round(float(val), 4)
        return params

    def _calcular_jcc(self, u_i: np.ndarray, poblacion: np.ndarray) -> float:
        """Calcula el término de señalización célula-célula J_cc en espacio normalizado."""
        dif_sq = np.sum((poblacion - u_i) ** 2, axis=1)
        atraccion = np.sum(-self.d_attract * np.exp(-self.w_attract * dif_sq))
        repulsion = np.sum(self.h_repellant * np.exp(-self.w_repellant * dif_sq))
        return float(atraccion + repulsion)

    def optimizar(self, ejecucion_id: int, semilla: int) -> dict:
        """Ejecuta los ciclos de eliminación-dispersión, reproducción y quimiotaxis."""
        rng = np.random.default_rng(semilla)
        t_inicio_corrida = time.perf_counter()

        # Población inicial uniforme en [0, 1]^dim
        poblacion = rng.uniform(0.0, 1.0, size=(self.S, self.dim))
        costos = np.zeros(self.S, dtype=float)
        chrfs = np.zeros(self.S, dtype=float)

        mejor_objetivo = float("inf")
        mejor_chrf = -1.0
        mejores_params = None

        # Evaluación de la población inicial
        for i in range(self.S):
            params = self.decodificar(poblacion[i])
            obj, chrf_val, _ = self.funcion_objetivo(params)
            costos[i] = obj
            chrfs[i] = chrf_val
            if obj < mejor_objetivo:
                mejor_objetivo = obj
                mejor_chrf = chrf_val
                mejores_params = params.copy()

        registros = []
        iteracion_global = 0
        total_iteraciones = self.Ned * self.Nre * self.Nc

        print(
            f"\n--- Ejecución {ejecucion_id} (Semilla {semilla}) | "
            f"Mejor inicial: f(x)={mejor_objetivo:.4f} (chrF={mejor_chrf:.4f}) ---"
        )

        # Ciclo 1: Eliminación-dispersión
        for l in range(1, self.Ned + 1):
            # Ciclo 2: Reproducción
            for k in range(1, self.Nre + 1):
                salud = np.zeros(self.S, dtype=float)

                # Ciclo 3: Quimiotaxis
                for j in range(1, self.Nc + 1):
                    iteracion_global += 1

                    for i in range(self.S):
                        t_eval_inicio = time.perf_counter()

                        jcc_actual = self._calcular_jcc(poblacion[i], poblacion)
                        j_last = costos[i] + jcc_actual
                        salud[i] += j_last

                        # Giro (Tumble): dirección unitaria aleatoria
                        delta = rng.uniform(-1.0, 1.0, size=self.dim)
                        norma = np.linalg.norm(delta)
                        if norma == 0.0:
                            delta = np.ones(self.dim)
                            norma = np.linalg.norm(delta)
                        direccion = delta / norma

                        # Paso quimiotáctico
                        u_nuevo = np.clip(poblacion[i] + self.C * direccion, 0.0, 1.0)
                        params_nuevo = self.decodificar(u_nuevo)
                        obj_nuevo, chrf_nuevo, _ = self.funcion_objetivo(params_nuevo)

                        poblacion[i] = u_nuevo
                        costos[i] = obj_nuevo
                        chrfs[i] = chrf_nuevo

                        if obj_nuevo < mejor_objetivo:
                            mejor_objetivo = obj_nuevo
                            mejor_chrf = chrf_nuevo
                            mejores_params = params_nuevo.copy()

                        j_sw_nuevo = obj_nuevo + self._calcular_jcc(poblacion[i], poblacion)
                        salud[i] += j_sw_nuevo

                        # Nado (Swim): avanzar en la misma dirección mientras mejore
                        m = 0
                        while m < self.Ns:
                            m += 1
                            if j_sw_nuevo < j_last:
                                j_last = j_sw_nuevo
                                u_nado = np.clip(poblacion[i] + self.C * direccion, 0.0, 1.0)
                                params_nado = self.decodificar(u_nado)
                                obj_nado, chrf_nado, _ = self.funcion_objetivo(params_nado)

                                poblacion[i] = u_nado
                                costos[i] = obj_nado
                                chrfs[i] = chrf_nado

                                if obj_nado < mejor_objetivo:
                                    mejor_objetivo = obj_nado
                                    mejor_chrf = chrf_nado
                                    mejores_params = params_nado.copy()

                                j_sw_nuevo = obj_nado + self._calcular_jcc(poblacion[i], poblacion)
                                salud[i] += j_sw_nuevo
                            else:
                                break

                        t_paso = round(time.perf_counter() - t_eval_inicio, 4)
                        params_act = self.decodificar(poblacion[i])

                        registros.append({
                            "ejecucion": ejecucion_id,
                            "semilla": semilla,
                            "iteracion": iteracion_global,
                            "ciclo_ed": l,
                            "ciclo_re": k,
                            "paso_c": j,
                            "solucion": i + 1,
                            "num_beams": params_act["num_beams"],
                            "length_penalty": params_act["length_penalty"],
                            "repetition_penalty": params_act["repetition_penalty"],
                            "parametros": (
                                f"beams={params_act['num_beams']}; "
                                f"lp={params_act['length_penalty']:.4f}; "
                                f"rp={params_act['repetition_penalty']:.4f}"
                            ),
                            "chrf_validacion": round(float(chrfs[i]), 4),
                            "objetivo": round(float(costos[i]), 4),
                            "mejor_acumulado": round(float(mejor_objetivo), 4),
                            "mejor_chrf_acumulado": round(float(mejor_chrf), 4),
                            "tiempo_s": t_paso,
                        })

                    print(
                        f"  Iter {iteracion_global:02d}/{total_iteraciones} "
                        f"(ED={l}, RE={k}, C={j}) | Mejor f(x): {mejor_objetivo:.4f} "
                        f"| Mejor chrF val: {mejor_chrf:.4f} | Params: {mejores_params}"
                    )

                # Fase de Reproducción (mantener la mitad más saludable y duplicarla)
                orden = np.argsort(salud)
                mejores_idx = orden[: self.Sr]
                poblacion = np.vstack([poblacion[mejores_idx], poblacion[mejores_idx].copy()])
                costos = np.concatenate([costos[mejores_idx], costos[mejores_idx].copy()])
                chrfs = np.concatenate([chrfs[mejores_idx], chrfs[mejores_idx].copy()])

            # Fase de Eliminación-Dispersión (omitir después de la última iteración)
            if l < self.Ned:
                for i in range(self.S):
                    if rng.random() < self.Ped:
                        poblacion[i] = rng.uniform(0.0, 1.0, size=self.dim)
                        params_ed = self.decodificar(poblacion[i])
                        obj_ed, chrf_ed, _ = self.funcion_objetivo(params_ed)
                        costos[i] = obj_ed
                        chrfs[i] = chrf_ed
                        if obj_ed < mejor_objetivo:
                            mejor_objetivo = obj_ed
                            mejor_chrf = chrf_ed
                            mejores_params = params_ed.copy()

        duracion_total = round(time.perf_counter() - t_inicio_corrida, 2)
        return {
            "ejecucion": ejecucion_id,
            "semilla": semilla,
            "iteraciones": total_iteraciones,
            "mejor_objetivo": round(float(mejor_objetivo), 4),
            "mejor_chrf_validacion": round(float(mejor_chrf), 4),
            "mejores_parametros": mejores_params,
            "duracion_s": duracion_total,
            "registros": registros,
        }
