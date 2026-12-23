import { useCallback, useEffect, useState } from 'react'
import { Eye, History, ImageIcon, Trash2, X } from 'lucide-react'
import Alert from '../components/common/Alert'
import LoadingSpinner from '../components/common/LoadingSpinner'
import AuthImage from '../components/common/AuthImage'
import { getErrorMessage } from '../services/api'
import { deletePrediction, getHistory, getPrediction } from '../services/predictions'
import { CLASS_NAMES, colorFor, labelFor } from '../utils/classes'
import { formatDateTime, formatPercent } from '../utils/format'

export default function PredictionHistory() {
  const [items, setItems] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [detail, setDetail] = useState(null)
  const [deletingId, setDeletingId] = useState(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const data = await getHistory(0, 200)
      setItems(data.items || [])
      setError('')
    } catch (err) {
      setError(getErrorMessage(err, 'Unable to load prediction history.'))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    load()
  }, [load])

  async function openDetail(id) {
    try {
      const data = await getPrediction(id)
      setDetail(data)
    } catch (err) {
      setError(getErrorMessage(err, 'Unable to load prediction details.'))
    }
  }

  async function handleDelete(id) {
    if (!window.confirm('Delete this prediction and its uploaded image?')) return
    setDeletingId(id)
    try {
      await deletePrediction(id)
      setItems((prev) => prev.filter((item) => item.id !== id))
      if (detail?.id === id) setDetail(null)
      setError('')
    } catch (err) {
      setError(getErrorMessage(err, 'Unable to delete prediction.'))
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="space-y-5">
      <Alert type="error" message={error} onClose={() => setError('')} />

      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-base font-bold text-slate-900">Your Analyses</h2>
          <p className="text-xs text-slate-500">{items.length} saved prediction{items.length === 1 ? '' : 's'}</p>
        </div>
        <button type="button" onClick={load} className="btn-secondary">
          Refresh
        </button>
      </div>

      {loading ? (
        <div className="card flex min-h-[300px] items-center justify-center">
          <LoadingSpinner label="Loading history..." />
        </div>
      ) : items.length === 0 ? (
        <div className="card flex flex-col items-center justify-center py-16 text-center">
          <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-slate-100 text-slate-400">
            <History className="h-7 w-7" />
          </div>
          <h3 className="mt-4 text-base font-semibold text-slate-800">No prediction history yet</h3>
          <p className="mt-1 text-sm text-slate-500">Images you analyze will appear here.</p>
        </div>
      ) : (
        <div className="card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50/80 text-xs font-semibold uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-5 py-3.5">Image</th>
                  <th className="px-5 py-3.5">Detected Conditions</th>
                  <th className="px-5 py-3.5">Date</th>
                  <th className="px-5 py-3.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {items.map((item) => (
                  <tr key={item.id} className="transition hover:bg-slate-50/70">
                    <td className="px-5 py-3.5">
                      <div className="flex items-center gap-3">
                        <AuthImage
                          predictionId={item.id}
                          alt={`Analysis #${item.id}`}
                          className="h-12 w-16 rounded-lg border border-slate-200 object-cover"
                        />
                        <span className="text-xs font-medium text-slate-500">#{item.id}</span>
                      </div>
                    </td>
                    <td className="px-5 py-3.5">
                      <div className="flex flex-wrap gap-1.5">
                        {(item.detected_classes || []).length ? (
                          item.detected_classes.map((name) => (
                            <span
                              key={name}
                              className="rounded-md px-2 py-1 text-xs font-medium"
                              style={{ color: colorFor(name), backgroundColor: `${colorFor(name)}14` }}
                            >
                              {labelFor(name)}
                            </span>
                          ))
                        ) : (
                          <span className="text-xs text-slate-500">None detected</span>
                        )}
                      </div>
                    </td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-xs text-slate-600">
                      {formatDateTime(item.created_at)}
                    </td>
                    <td className="px-5 py-3.5 text-right">
                      <div className="inline-flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => openDetail(item.id)}
                          className="rounded-lg p-2 text-slate-500 transition hover:bg-brand-50 hover:text-brand-700"
                          aria-label={`View details for prediction ${item.id}`}
                        >
                          <Eye className="h-4 w-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDelete(item.id)}
                          disabled={deletingId === item.id}
                          className="rounded-lg p-2 text-slate-500 transition hover:bg-red-50 hover:text-red-600 disabled:opacity-50"
                          aria-label={`Delete prediction ${item.id}`}
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {detail && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <div className="absolute inset-0 bg-slate-900/50" onClick={() => setDetail(null)} />
          <div className="card relative z-10 max-h-[90vh] w-full max-w-2xl overflow-y-auto p-6">
            <div className="mb-5 flex items-start justify-between gap-4">
              <div>
                <h3 className="text-lg font-bold text-slate-900">Prediction #{detail.id}</h3>
                <p className="text-xs text-slate-500">
                  {formatDateTime(detail.created_at)} · Model v{detail.model_version}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setDetail(null)}
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
                aria-label="Close details"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="grid gap-6 sm:grid-cols-2">
              <div className="flex items-center justify-center overflow-hidden rounded-xl border border-slate-200 bg-slate-950">
                <AuthImage
                  predictionId={detail.id}
                  alt={`Dental image for prediction #${detail.id}`}
                  className="max-h-72 w-full object-contain"
                  fallbackClassName="h-72 w-full"
                />
              </div>
              <div className="space-y-3">
                {CLASS_NAMES.map((name) => {
                  const value = detail.prediction_results?.[name] ?? 0
                  const detected = (detail.detected_classes || []).includes(name)
                  const pct = Math.round(Math.min(Math.max(Number(value), 0), 1) * 100)
                  return (
                    <div key={name}>
                      <div className="mb-1 flex items-center justify-between text-xs">
                        <span className={`font-medium ${detected ? 'text-slate-900' : 'text-slate-500'}`}>
                          {labelFor(name)} {detected && <span className="text-brand-700">· Detected</span>}
                        </span>
                        <span className="font-semibold tabular-nums text-slate-700">{formatPercent(value)}</span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${pct}%`, backgroundColor: detected ? colorFor(name) : '#cbd5e1' }}
                        />
                      </div>
                    </div>
                  )
                })}
                <p className="flex items-center gap-1.5 pt-2 text-[11px] text-slate-400">
                  <ImageIcon className="h-3.5 w-3.5" /> AI-assisted result requiring professional dental assessment.
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
