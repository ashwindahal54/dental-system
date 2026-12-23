import api from './api'

export async function analyzeImage(file) {
  const formData = new FormData()
  formData.append('file', file)
  const { data } = await api.post('/predictions/analyze', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export async function getHistory(skip = 0, limit = 100) {
  const { data } = await api.get('/predictions/history', { params: { skip, limit } })
  return data
}

export async function getPrediction(id) {
  const { data } = await api.get(`/predictions/${id}`)
  return data
}

export async function deletePrediction(id) {
  await api.delete(`/predictions/${id}`)
}

export function predictionImageUrl(id) {
  return `${api.defaults.baseURL}/predictions/${id}/image`
}

export async function getPredictionImageBlob(id) {
  const { data } = await api.get(`/predictions/${id}/image`, { responseType: 'blob' })
  return data
}
