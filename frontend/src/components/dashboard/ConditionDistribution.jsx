import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { CLASS_NAMES, colorFor, labelFor } from '../../utils/classes'

export default function ConditionDistribution({ predictions }) {
  const counts = CLASS_NAMES.map((name) => ({
    name: labelFor(name).replace(' ', '\n'),
    label: labelFor(name),
    count: predictions.filter((item) => (item.detected_classes || []).includes(name)).length,
    fill: colorFor(name),
  }))

  return (
    <div className="card p-5">
      <div className="mb-4">
        <h2 className="text-sm font-semibold text-slate-900">Detected Conditions</h2>
        <p className="text-xs text-slate-500">Frequency across all analyzed images</p>
      </div>
      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={counts} margin={{ top: 4, right: 8, left: -24, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
            <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#64748b' }} axisLine={false} tickLine={false} />
            <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#64748b' }} axisLine={false} tickLine={false} />
            <Tooltip
              cursor={{ fill: '#f1f5f9' }}
              formatter={(value, _name, props) => [value, props.payload.label]}
              contentStyle={{ borderRadius: 12, border: '1px solid #e2e8f0', fontSize: 12 }}
            />
            <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={42}>
              {counts.map((entry) => (
                <Cell key={entry.label} fill={entry.fill} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
