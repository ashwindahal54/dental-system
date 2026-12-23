import { CalendarDays, LogOut, Mail, ShieldCheck, User } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { getErrorMessage } from '../services/api'
import { formatDateTime } from '../utils/format'

export default function Profile() {
  const { user, logout } = useAuth()

  const rows = [
    { label: 'Full Name', value: user?.full_name, Icon: User },
    { label: 'Email Address', value: user?.email, Icon: Mail },
    { label: 'Account Status', value: user?.is_active ? 'Active' : 'Inactive', Icon: ShieldCheck },
    { label: 'Member Since', value: formatDateTime(user?.created_at), Icon: CalendarDays },
    { label: 'User ID', value: `#${user?.id}`, Icon: null },
  ]

  return (
    <div className="max-w-3xl space-y-6">
      <div className="card p-6">
        <div className="flex flex-wrap items-center gap-4 border-b border-slate-100 pb-6">
          <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-brand-100 text-2xl font-bold text-brand-700">
            {(user?.full_name || 'U').charAt(0).toUpperCase()}
          </div>
          <div>
            <h2 className="text-xl font-bold text-slate-900">{user?.full_name}</h2>
            <p className="text-sm text-slate-500">{user?.email}</p>
          </div>
        </div>

        <dl className="divide-y divide-slate-100">
          {rows.map(({ label, value, Icon }) => (
            <div key={label} className="flex items-center justify-between gap-4 py-4">
              <dt className="flex items-center gap-2.5 text-sm font-medium text-slate-600">
                {Icon && <Icon className="h-4 w-4 text-slate-400" />}
                {label}
              </dt>
              <dd className="text-sm font-semibold text-slate-900">{value || '—'}</dd>
            </div>
          ))}
        </dl>
      </div>

      <div className="card flex flex-wrap items-center justify-between gap-4 p-6">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">Session</h3>
          <p className="text-xs text-slate-500">Signing out removes your authentication token from this device.</p>
        </div>
        <button type="button" onClick={logout} className="btn-secondary text-red-700 hover:bg-red-50">
          <LogOut className="h-4 w-4" /> Sign out
        </button>
      </div>
    </div>
  )
}
