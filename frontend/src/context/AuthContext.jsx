import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { TOKEN_KEY } from '../services/api'
import { fetchCurrentUser, login as loginRequest, logout as logoutRequest, register as registerRequest } from '../services/auth'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY))
  const [loading, setLoading] = useState(Boolean(localStorage.getItem(TOKEN_KEY)))

  const clearSession = useCallback(() => {
    localStorage.removeItem(TOKEN_KEY)
    setToken(null)
    setUser(null)
    setLoading(false)
  }, [])

  useEffect(() => {
    const handleUnauthorized = () => clearSession()
    window.addEventListener('auth:unauthorized', handleUnauthorized)
    return () => window.removeEventListener('auth:unauthorized', handleUnauthorized)
  }, [clearSession])

  useEffect(() => {
    if (!token) {
      setLoading(false)
      return
    }
    let active = true
    fetchCurrentUser()
      .then((data) => {
        if (active) setUser(data)
      })
      .catch(() => {
        if (active) clearSession()
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [token, clearSession])

  const login = useCallback(async (credentials) => {
    const data = await loginRequest(credentials)
    localStorage.setItem(TOKEN_KEY, data.access_token)
    setToken(data.access_token)
    const currentUser = await fetchCurrentUser()
    setUser(currentUser)
    return currentUser
  }, [])

  const register = useCallback(async (payload) => {
    const created = await registerRequest(payload)
    const data = await loginRequest({ email: payload.email, password: payload.password })
    localStorage.setItem(TOKEN_KEY, data.access_token)
    setToken(data.access_token)
    setUser(created)
    return created
  }, [])

  const logout = useCallback(async () => {
    await logoutRequest()
    clearSession()
  }, [clearSession])

  return (
    <AuthContext.Provider value={{ user, token, loading, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  const context = useContext(AuthContext)
  if (!context) throw new Error('useAuth must be used inside AuthProvider')
  return context
}
