import {
  guardarPrediccionML,
  limpiarPrediccionesML,
  obtenerPrediccionesGuardadas,
  obtenerUsuariosParaML,
  UsuarioML,
} from './ml.repository.js';

type RiesgoLaboral = 'BAJO' | 'MEDIO' | 'ALTO';

type RegistroDataset = {
  usuario_id: number;
  nombre_completo: string;
  correo: string;
  rol: string;
  activo: number;
  antiguedad_meses: number;
  dias_vacaciones_disponibles: number;
  score_riesgo: number;
  ausencias_estimadas: number;
  riesgo_real: RiesgoLaboral;
};

type PrediccionML = RegistroDataset & {
  riesgo_predicho: RiesgoLaboral;
  probabilidad: number;
  recomendacion: string;
};

function calcularAntiguedadMeses(fechaIngreso?: string | null) {
  if (!fechaIngreso) return 0;

  const inicio = new Date(fechaIngreso);
  const hoy = new Date();

  if (Number.isNaN(inicio.getTime())) return 0;

  const anios = hoy.getFullYear() - inicio.getFullYear();
  const meses = hoy.getMonth() - inicio.getMonth();

  return Math.max(0, anios * 12 + meses);
}

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function redondear(value: number, decimals = 2) {
  return Number(value.toFixed(decimals));
}

function calcularScoreRiesgo(usuario: UsuarioML) {
  const antiguedadMeses = calcularAntiguedadMeses(usuario.fecha_ingreso);
  const diasVacaciones = Number(usuario.dias_vacaciones_disponibles ?? 12);
  const rol = String(usuario.rol_nombre || '').toLowerCase();

  let score = 35;

  if (!usuario.activo) score += 25;
  if (antiguedadMeses <= 3) score += 18;
  if (antiguedadMeses > 3 && antiguedadMeses <= 12) score += 8;
  if (diasVacaciones <= 2) score += 18;
  if (diasVacaciones >= 14) score -= 8;
  if (rol.includes('admin')) score -= 6;

  return clamp(score, 5, 95);
}

function clasificarRiesgo(score: number): RiesgoLaboral {
  if (score >= 70) return 'ALTO';
  if (score >= 45) return 'MEDIO';
  return 'BAJO';
}

function estimarAusencias(score: number, antiguedadMeses: number, diasVacaciones: number) {
  const base = score / 18;
  const ajusteAntiguedad = antiguedadMeses <= 3 ? 1.2 : 0;
  const ajusteVacaciones = diasVacaciones <= 2 ? 0.8 : 0;

  return redondear(clamp(base + ajusteAntiguedad + ajusteVacaciones, 0, 12));
}

function recomendacionPorRiesgo(riesgo: RiesgoLaboral) {
  if (riesgo === 'ALTO') {
    return 'Requiere seguimiento preventivo inmediato por parte de RRHH. Revisar asistencia, carga laboral y posibles incidencias.';
  }

  if (riesgo === 'MEDIO') {
    return 'Dar seguimiento moderado. Recomendar revisión de hábitos de asistencia y comunicación con el empleado.';
  }

  return 'Sin alertas críticas. Mantener monitoreo normal dentro del periodo laboral.';
}

function crearDataset(usuarios: UsuarioML[]): RegistroDataset[] {
  return usuarios.map((usuario) => {
    const antiguedadMeses = calcularAntiguedadMeses(usuario.fecha_ingreso);
    const diasVacaciones = Number(usuario.dias_vacaciones_disponibles ?? 12);
    const score = calcularScoreRiesgo(usuario);
    const riesgo = clasificarRiesgo(score);

    return {
      usuario_id: usuario.id,
      nombre_completo: `${usuario.nombre} ${usuario.apellido}`.trim(),
      correo: usuario.correo,
      rol: usuario.rol_nombre,
      activo: usuario.activo,
      antiguedad_meses: antiguedadMeses,
      dias_vacaciones_disponibles: diasVacaciones,
      score_riesgo: score,
      ausencias_estimadas: estimarAusencias(score, antiguedadMeses, diasVacaciones),
      riesgo_real: riesgo,
    };
  });
}

function distanciaEuclidiana(a: RegistroDataset, b: RegistroDataset) {
  const f1 = a.antiguedad_meses - b.antiguedad_meses;
  const f2 = a.dias_vacaciones_disponibles - b.dias_vacaciones_disponibles;
  const f3 = a.score_riesgo - b.score_riesgo;
  const f4 = a.activo - b.activo;

  return Math.sqrt(f1 * f1 + f2 * f2 + f3 * f3 + f4 * f4);
}

function predecirRiesgoKNN(
  registro: RegistroDataset,
  entrenamiento: RegistroDataset[],
  k = 3
): RiesgoLaboral {
  const vecinos = entrenamiento
    .filter((item) => item.usuario_id !== registro.usuario_id)
    .map((item) => ({
      riesgo: item.riesgo_real,
      distancia: distanciaEuclidiana(registro, item),
    }))
    .sort((a, b) => a.distancia - b.distancia)
    .slice(0, k);

  const conteo = vecinos.reduce<Record<string, number>>((acc, item) => {
    acc[item.riesgo] = (acc[item.riesgo] || 0) + 1;
    return acc;
  }, {});

  const ganador = Object.entries(conteo).sort((a, b) => b[1] - a[1])[0];

  return (ganador?.[0] as RiesgoLaboral) || registro.riesgo_real;
}

function calcularProbabilidad(score: number) {
  return redondear(clamp(score + 4, 10, 98));
}

function calcularEvaluacion(dataset: RegistroDataset[], predicciones: PrediccionML[]) {
  if (!dataset.length || !predicciones.length) {
    return {
      accuracy: 0,
      mae: 0,
      mse: 0,
      total_registros: 0,
      descripcion: 'No hay datos suficientes para evaluar el modelo.',
    };
  }

  const aciertos = predicciones.filter(
    (item) => item.riesgo_predicho === item.riesgo_real
  ).length;

  const erroresAbsolutos = predicciones.map((item) =>
    Math.abs(item.ausencias_estimadas - item.score_riesgo / 18)
  );

  const erroresCuadraticos = erroresAbsolutos.map((item) => item * item);

  const mae =
    erroresAbsolutos.reduce((acc, item) => acc + item, 0) / erroresAbsolutos.length;

  const mse =
    erroresCuadraticos.reduce((acc, item) => acc + item, 0) /
    erroresCuadraticos.length;

  const accuracy = (aciertos / predicciones.length) * 100;

  return {
    accuracy: redondear(accuracy),
    mae: redondear(mae, 4),
    mse: redondear(mse, 4),
    total_registros: dataset.length,
    descripcion:
      'Evaluación del modelo supervisado mediante clasificación KNN y estimación de ausencias.',
  };
}

function crearResumen(dataset: RegistroDataset[], predicciones: PrediccionML[]) {
  const total = dataset.length;
  const alto = predicciones.filter((item) => item.riesgo_predicho === 'ALTO').length;
  const medio = predicciones.filter((item) => item.riesgo_predicho === 'MEDIO').length;
  const bajo = predicciones.filter((item) => item.riesgo_predicho === 'BAJO').length;

  return {
    total_empleados: total,
    riesgo_alto: alto,
    riesgo_medio: medio,
    riesgo_bajo: bajo,
    modelo_clasificacion: 'KNN educativo',
    modelo_regresion: 'Estimación lineal de ausencias',
    objetivo:
      'Clasificar empleados por nivel de riesgo laboral y estimar ausencias del próximo periodo.',
  };
}

async function ejecutarAnalisisSupervisado() {
  const usuarios = await obtenerUsuariosParaML();
  const dataset = crearDataset(usuarios);

  const entrenamiento = dataset.length >= 4 ? dataset.filter((_, index) => index % 3 !== 0) : dataset;

  const predicciones: PrediccionML[] = dataset.map((registro) => {
    const riesgoPredicho =
      entrenamiento.length > 1
        ? predecirRiesgoKNN(registro, entrenamiento, 3)
        : registro.riesgo_real;

    return {
      ...registro,
      riesgo_predicho: riesgoPredicho,
      probabilidad: calcularProbabilidad(registro.score_riesgo),
      recomendacion: recomendacionPorRiesgo(riesgoPredicho),
    };
  });

  const evaluacion = calcularEvaluacion(dataset, predicciones);
  const resumen = crearResumen(dataset, predicciones);

  return {
    resumen,
    evaluacion,
    dataset,
    predicciones,
  };
}

export async function obtenerDatasetML() {
  const usuarios = await obtenerUsuariosParaML();
  return crearDataset(usuarios);
}

export async function obtenerResumenML() {
  const analisis = await ejecutarAnalisisSupervisado();

  return {
    resumen: analisis.resumen,
    evaluacion: analisis.evaluacion,
  };
}

export async function obtenerPrediccionesML() {
  const analisis = await ejecutarAnalisisSupervisado();

  return {
    predicciones: analisis.predicciones,
    evaluacion: analisis.evaluacion,
  };
}

export async function obtenerEvaluacionML() {
  const analisis = await ejecutarAnalisisSupervisado();

  return analisis.evaluacion;
}

export async function entrenarModeloML() {
  const analisis = await ejecutarAnalisisSupervisado();

  await limpiarPrediccionesML();

  for (const item of analisis.predicciones) {
    await guardarPrediccionML({
      usuario_id: item.usuario_id,
      nombre_completo: item.nombre_completo,
      correo: item.correo,
      tipo_modelo: 'KNN_CLASIFICACION_RIESGO_LABORAL',
      riesgo: item.riesgo_predicho,
      probabilidad: item.probabilidad,
      prediccion_ausencias: item.ausencias_estimadas,
      mae: analisis.evaluacion.mae,
      mse: analisis.evaluacion.mse,
      accuracy: analisis.evaluacion.accuracy,
      recomendacion: item.recomendacion,
    });
  }

  const guardadas = await obtenerPrediccionesGuardadas();

  return {
    message: 'Modelo supervisado ejecutado correctamente.',
    resumen: analisis.resumen,
    evaluacion: analisis.evaluacion,
    predicciones: analisis.predicciones,
    guardadas,
  };
}