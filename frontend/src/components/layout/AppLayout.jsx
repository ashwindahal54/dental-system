import { useState } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import { X } from 'lucide-react'
import Sidebar from './Sidebar'
import Topbar from './Topbar'

const TITLES = {
  '/dashboard': ['Dashboard', 'Overview of your dental image analyses'],
  '/analyze': ['Image Analysis', 'Upload a dental image to detect conditions'],
  '/history': ['Prediction History', 'Review and manage past analyses'],
  '/profile': ['User Profile', 'Your account details'],
}

export default function AppLayout() {
  const { pathname } = useLocation()
  const [menuOpen, setMenuOpen] = useState(false)
  const [title, subtitle] = TITLES[pathname] || ['DentalVision AI', '']

  return (
    <div className="min-h-screen bg-slate-50">
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 lg:block">
        <Sidebar />
      </aside>

      {menuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-slate-900/40" onClick={() => setMenuOpen(false)} />
          <div className="relative h-full w-72 max-w-[85vw]">
            <button
              type="button"
              onClick={() => setMenuOpen(false)}
              className="absolute right-3 top-5 z-10 rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
              aria-label="Close navigation"
            >
              <X className="h-5 w-5" />
            </button>
            <Sidebar onNavigate={() => setMenuOpen(false)} />
          </div>
        </div>
      )}

      <div className="lg:pl-64">
        <Topbar title={title} subtitle={subtitle} onOpenMenu={() => setMenuOpen(true)} />
        <main className="mx-auto max-w-6xl px-5 py-7 lg:px-8">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
