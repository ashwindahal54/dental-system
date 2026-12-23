import { useEffect, useState } from 'react'
import { ImageOff } from 'lucide-react'
import { getPredictionImageBlob } from '../../services/predictions'

export default function AuthImage({ predictionId, alt, className, fallbackClassName = '' }) {
  const [src, setSrc] = useState(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let active = true
    let objectUrl = null
    setSrc(null)
    setFailed(false)

    getPredictionImageBlob(predictionId)
      .then((blob) => {
        if (!active) return
        objectUrl = URL.createObjectURL(blob)
        setSrc(objectUrl)
      })
      .catch(() => {
        if (active) setFailed(true)
      })

    return () => {
      active = false
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [predictionId])

  if (failed) {
    return (
      <div className={`flex items-center justify-center bg-slate-100 text-slate-400 ${fallbackClassName || className}`}>
        <ImageOff className="h-5 w-5" />
      </div>
    )
  }

  if (!src) {
    return <div className={`animate-pulse bg-slate-200 ${className}`} aria-label="Loading image" />
  }

  return <img src={src} alt={alt} className={className} />
}
