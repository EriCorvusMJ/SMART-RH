import fs from 'fs';
import path from 'path';
import XLSX from 'xlsx';
import { pool } from '../src/config/db.js'; // ruta a tu pool de MySQL

const UPLOADS_DIR = path.resolve('./uploads');

function ensureUploads() {
  if (!fs.existsSync(UPLOADS_DIR)) fs.mkdirSync(UPLOADS_DIR, { recursive: true });
}

export async function generarArchivosETL() {
  ensureUploads();

  // Export empleados.csv
  const [usuarios]: any = await pool.query(
    'SELECT id, nombre, apellido, correo, rol_id FROM usuarios'
  );
  const csvHeader = 'id,nombre,apellido,correo,rol_id\n';
  const csvData = usuarios
    .map((u: any) => `${u.id},${u.nombre},${u.apellido},${u.correo},${u.rol_id}`)
    .join('\n');
  fs.writeFileSync(path.join(UPLOADS_DIR, 'empleados.csv'), csvHeader + csvData, 'utf8');

  // Export nomina.xlsx
  const [nominas]: any = await pool.query(
    'SELECT id, usuario_id, salario_base, periodo_inicio, periodo_fin FROM nominas'
  );
  const wb = XLSX.utils.book_new();
  const ws = XLSX.utils.json_to_sheet(nominas);
  XLSX.utils.book_append_sheet(wb, ws, 'Nomina');
  XLSX.writeFile(wb, path.join(UPLOADS_DIR, 'nomina.xlsx'));

  // Export asistencias.json
  const [asistencias]: any = await pool.query(
    'SELECT id, usuario_id, fecha, hora_entrada, hora_salida, estado, qr_token, created_at, updated_at FROM asistencias'
  );
  fs.writeFileSync(
    path.join(UPLOADS_DIR, 'asistencias.json'),
    JSON.stringify(asistencias, null, 2),
    'utf8'
  );

  console.log('✅ Archivos ETL generados');

  return {
    empleados: path.join(UPLOADS_DIR, 'empleados.csv'),
    nomina: path.join(UPLOADS_DIR, 'nomina.xlsx'),
    asistencias: path.join(UPLOADS_DIR, 'asistencias.json'),
  };
}