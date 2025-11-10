import React from 'react'

const ConfusionMatrix = ({ confusionMatrix }) => {
  if (!confusionMatrix || !confusionMatrix.matrix) {
    return null
  }

  const { matrix, labels } = confusionMatrix
  // Normalizar por filas (balancear por soporte de clase real)
  const rowSums = matrix.map(row => row.reduce((a, b) => a + b, 0))
  const normalized = matrix.map((row, i) => row.map(v => (rowSums[i] > 0 ? v / rowSums[i] : 0)))
  const maxPct = Math.max(...normalized.flat())

  // Estilo de celda basado en intensidad (paleta cyan)
  const getCellStyle = (value) => {
    const intensity = value / (maxPct || 1)
    // De #ecfeff (cyan-50) a #06b6d4 (cyan-500)
    const start = { r: 236, g: 254, b: 255 } // #ecfeff
    const end = { r: 6, g: 182, b: 212 }     // #06b6d4
    const r = Math.round(start.r + (end.r - start.r) * intensity)
    const g = Math.round(start.g + (end.g - start.g) * intensity)
    const b = Math.round(start.b + (end.b - start.b) * intensity)
    const color = intensity > 0.6 ? '#ffffff' : '#0f172a' // blanco o slate-900
    return { backgroundColor: `rgb(${r}, ${g}, ${b})`, color }
  }

  return (
    <div className="bg-white rounded-2xl shadow-lg p-6 mb-6 border border-gray-100">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-lg font-semibold text-gray-800">Matriz de Confusión (balanceada por fila)</h3>
        <div className="hidden sm:flex items-center gap-2 text-xs text-gray-600">
          <span className="px-2 py-1 rounded-md bg-cyan-50 border border-cyan-100">Bajo</span>
          <span className="px-2 py-1 rounded-md bg-cyan-200 border border-cyan-200">Medio</span>
          <span className="px-2 py-1 rounded-md bg-cyan-400 border border-cyan-400 text-white">Alto</span>
        </div>
      </div>
      <div className="overflow-x-auto">
        <table className="min-w-full border border-gray-200 rounded-xl overflow-hidden">
          <thead className="bg-gradient-to-r from-gray-50 to-gray-100">
            <tr>
              <th className="px-3 py-3 text-xs font-semibold text-gray-700 text-left">Real \\ Predicho</th>
              {labels.map((label, i) => (
                <th key={i} className="px-3 py-3 text-xs font-semibold text-gray-700 text-center">{label}</th>
              ))}
            </tr>
          </thead>
          <tbody className="bg-white divide-y divide-gray-200">
            {matrix.map((row, rowIndex) => (
              <tr key={rowIndex}>
                <td className="px-3 py-3 text-sm font-semibold text-gray-800">{labels[rowIndex]}</td>
                {row.map((value, colIndex) => {
                  const pct = normalized[rowIndex][colIndex]
                  const style = getCellStyle(pct)
                  return (
                    <td key={colIndex} className="px-2 py-2 text-center align-middle">
                      <div
                        className="rounded-lg px-3 py-3 transition-transform duration-200 hover:scale-[1.03] hover:shadow-md border border-transparent"
                        style={style}
                        title={`${labels[rowIndex]} → ${labels[colIndex]}`}
                      >
                        <div className="text-base font-bold tracking-wide">{value}</div>
                      </div>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export default ConfusionMatrix
