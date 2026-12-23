import api from './api'

export async function register({ full_name, email, password }) {
  const { data } = await api.post('/auth/register', { full_name, email, password })
  return data
}

export async function login({ email, password }) {
  const { data } = await api.post('/auth/login', { email, password })
  return data
}

export async function fetchCurrentUser() {
  const { data } = await api.get('/auth/me')
  return data
}

export async function fetchProfile() {
  const { data } = await api.get('/users/me')
  return data
}

export async function logout() {
  try {
    await api.post('/auth/logout')
  } catch {
    // Client-side token removal is authoritative for logout.
  }
}
