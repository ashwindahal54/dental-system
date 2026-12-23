import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react'

const VARIANTS = {
  error: { wrapper: 'border-red-200 bg-red-50 text-red-800', Icon: AlertCircle },
  success: { wrapper: 'border-emerald-200 bg-emerald-50 text-emerald-800', Icon: CheckCircle2 },
  info: { wrapper: 'border-sky-200 bg-sky-50 text-sky-800', Icon: Info },
}

export default function Alert({ type = 'error', message, onClose, className = '' }) {
  if (!message) return null
  const { wrapper, Icon } = VARIANTS[type] || VARIANTS.info
  return (
    <div className={`flex items-start gap-3 rounded-xl border px-4 py-3 text-sm ${wrapper} ${className}`} role="alert">
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <span className="flex-1 leading-relaxed">{message}</span>
      {onClose && (
        <button type="button" onClick={onClose} className="rounded p-0.5 opacity-70 hover:opacity-100" aria-label="Dismiss">
          <X className="h-4 w-4" />
        </button>
      )}
    </div>
  )
}
