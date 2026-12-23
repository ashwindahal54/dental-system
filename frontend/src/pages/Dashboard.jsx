import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, Images, ScanLine, Sparkles, Activity } from 'lucide-react'
import Alert from '../components/common/Alert'
import ConditionDistribution from '../components/dashboard/ConditionDistribution'
import RecentPredictions from '../components/dashboard/RecentPredictions'
import StatCard from '../components/dashboard/StatCard'
import LoadingSpinner from '../components/common/LoadingSpinner'
import { getErrorMessage } from '../services/api'
import { getHistory } from '../services/predictions'
import { CLASS_NAMES, labelFor } from '../utils/classes'

export default function Dashboard() {
  const [predictions, setPredictions] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    getHistory(0, 200)
      .then((data) => {
        if (active) setPredictions(data.items || [])
      })
      .catch((err) => {
        if (active) setError(getErrorMessage(err, 'Unable to load dashboard data.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const stats = useMemo(() => {
    const totalConditions = predictions.reduce((sum, item) => sum + (item.detected_classes || []).length, 0)
    const counts = CLASS_NAMES.map((name) => ({
      name,
      count: predictions.filter((item) => (item.detected_classes || []).includes(name)).length,
    }))
    const top = counts.reduce((best, current) => (current.count > best.count ? current : best), counts[0])
    return {
      totalConditions,
      topCondition: top.count > 0 ? labelFor(top.name) : '—',
      avgConditions: predictions.length ? (totalConditions / predictions.length).toFixed(1) : '0',
    }
  }, [predictions])

  if (loading) return <LoadingSpinner label="Loading dashboard..." />

  return (
    <div className="space-y-6">
      <Alert type="error" message={error} onClose={() => setError('')} />

      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl bg-gradient-to-r from-brand-700 to-teal-700 p-6 text-white shadow-card">
        <div>
          <h2 className="text-xl font-bold tracking-tight">Dental Image Screening</h2>
          <p className="mt-1 text-sm text-brand-50/90">
            Upload a JPG radiograph to screen for five dental conditions with our trained CNN model.
          </p>
        </div>
        <Link
          to="/analyze"
          className="inline-flex items-center gap-2 rounded-xl bg-white px-4 py-2.5 text-sm font-semibold text-brand-700 transition hover:bg-brand-50"
        >
          <ScanLine className="h-4 w-4" /> Analyze an image <ArrowRight className="h-4 w-4" />
        </Link>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Images Analyzed" value={predictions.length} icon={Images} hint="Total predictions saved" />
        <StatCard label="Conditions Detected" value={stats.totalConditions} icon={Activity} accent="sky" hint="Across all analyses" />
        <StatCard label="Most Common" value={stats.topCondition} icon={Sparkles} accent="violet" hint="Top detected condition" />
        <StatCard label="Avg. per Image" value={stats.avgConditions} icon={ScanLine} accent="amber" hint="Mean detected conditions" />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <ConditionDistribution predictions={predictions} />
        <RecentPredictions predictions={predictions} />
      </div>

      <p className="text-xs text-slate-400">
        AI-assisted screening results require professional dental assessment and are not a medical diagnosis.
      </p>
    </div>
  )
}
