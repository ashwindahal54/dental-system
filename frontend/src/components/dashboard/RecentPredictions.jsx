import { Link } from 'react-router-dom'
import { ArrowRight, ImageIcon } from 'lucide-react'
import { labelFor } from '../../utils/classes'
import { formatShortDate } from '../../utils/format'
import AuthImage from '../common/AuthImage'

export default function RecentPredictions({ predictions }) {
  return (
    <div className="card p-5">
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Recent Predictions</h2>
          <p className="text-xs text-slate-500">Latest analyzed dental images</p>
        </div>
        <Link to="/history" className="inline-flex items-center gap-1 text-xs font-semibold text-brand-700 hover:text-brand-800">
          View all <ArrowRight className="h-3.5 w-3.5" />
        </Link>
      </div>

      {predictions.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 py-10 text-slate-400">
          <ImageIcon className="h-8 w-8" />
          <p className="mt-2 text-sm">No analyses yet</p>
          <Link to="/analyze" className="mt-3 text-xs font-semibold text-brand-700 hover:underline">
            Analyze your first image
          </Link>
        </div>
      ) : (
        <div className="divide-y divide-slate-100">
          {predictions.slice(0, 5).map((item) => (
            <div key={item.id} className="flex items-center gap-3 py-3 first:pt-0 last:pb-0">
              <AuthImage
                predictionId={item.id}
                alt={`Analyzed dental image #${item.id}`}
                className="h-12 w-16 rounded-lg border border-slate-200 object-cover"
              />
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap gap-1">
                  {(item.detected_classes || []).length ? (
                    item.detected_classes.map((name) => (
                      <span
                        key={name}
                        className="rounded-md bg-brand-50 px-2 py-0.5 text-xs font-medium text-brand-700"
                      >
                        {labelFor(name)}
                      </span>
                    ))
                  ) : (
                    <span className="text-xs text-slate-500">No conditions detected</span>
                  )}
                </div>
                <p className="mt-1 text-xs text-slate-400">#{item.id} · {formatShortDate(item.created_at)}</p>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
