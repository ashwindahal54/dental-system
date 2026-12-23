import { CheckCircle2, Circle, ShieldAlert } from 'lucide-react'
import Alert from '../common/Alert'
import { CLASS_NAMES, colorFor, labelFor } from '../../utils/classes'
import { formatPercent } from '../../utils/format'

export default function PredictionResults({ result }) {
  if (!result) return null
  const { prediction = {}, detected_classes: detected = [], disclaimer, model_version } = result
  const detectedSet = new Set(detected)

  return (
    <div className="card p-6">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-bold text-slate-900">Analysis Results</h2>
          <p className="text-xs text-slate-500">Model version {model_version} · Multilabel classification</p>
        </div>
        <span className="rounded-full bg-brand-50 px-3 py-1 text-xs font-semibold text-brand-700">
          {detected.length} condition{detected.length === 1 ? '' : 's'} detected
        </span>
      </div>

      <div className="space-y-4">
        {CLASS_NAMES.map((name) => {
          const value = Number(prediction[name] ?? 0)
          const isDetected = detectedSet.has(name)
          const pct = Math.round(Math.min(Math.max(value, 0), 1) * 100)
          return (
            <div key={name}>
              <div className="mb-1.5 flex items-center justify-between text-sm">
                <span className="flex items-center gap-2 font-medium text-slate-800">
                  {isDetected ? (
                    <CheckCircle2 className="h-4 w-4 text-brand-600" />
                  ) : (
                    <Circle className="h-4 w-4 text-slate-300" />
                  )}
                  {labelFor(name)}
                  {isDetected && (
                    <span className="rounded-md bg-brand-50 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-brand-700">
                      Detected
                    </span>
                  )}
                </span>
                <span className={`font-semibold tabular-nums ${isDetected ? 'text-slate-900' : 'text-slate-500'}`}>
                  {formatPercent(value)}
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-full rounded-full transition-all duration-500"
                  style={{ width: `${pct}%`, backgroundColor: isDetected ? colorFor(name) : '#cbd5e1' }}
                />
              </div>
            </div>
          )
        })}
      </div>

      <div className="mt-6 border-t border-slate-100 pt-5">
        <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Detected Conditions</p>
        {detected.length ? (
          <div className="flex flex-wrap gap-2">
            {detected.map((name) => (
              <span
                key={name}
                className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-sm font-semibold"
                style={{ borderColor: `${colorFor(name)}40`, color: colorFor(name), backgroundColor: `${colorFor(name)}12` }}
              >
                <CheckCircle2 className="h-4 w-4" />
                {labelFor(name)}
              </span>
            ))}
          </div>
        ) : (
          <p className="text-sm text-slate-600">No conditions exceeded their detection threshold.</p>
        )}
      </div>

      <Alert
        type="info"
        className="mt-5"
        message={
          disclaimer ||
          'AI-assisted screening result only. This prediction is not a medical diagnosis and must be reviewed by a qualified dental professional.'
        }
      />
      <p className="mt-3 flex items-center gap-1.5 text-[11px] text-slate-400">
        <ShieldAlert className="h-3.5 w-3.5" /> Predictions are AI-assisted and require professional dental assessment.
      </p>
    </div>
  )
}
