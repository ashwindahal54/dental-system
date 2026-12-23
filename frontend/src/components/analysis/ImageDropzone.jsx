import { useRef, useState } from 'react'
import { ImagePlus, UploadCloud, X } from 'lucide-react'
import Alert from '../common/Alert'

const MAX_SIZE_BYTES = 10 * 1024 * 1024

export default function ImageDropzone({ file, previewUrl, onChange, onClear, disabled }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')

  function validateAndSet(candidate) {
    if (!candidate) return
    const isJpg = /\.jpe?g$/i.test(candidate.name) || ['image/jpeg', 'image/pjpeg'].includes(candidate.type)
    if (!isJpg) {
      setError('Please upload a JPG/JPEG dental image.')
      return
    }
    if (candidate.size > MAX_SIZE_BYTES) {
      setError('Image must be smaller than 10 MB.')
      return
    }
    setError('')
    onChange(candidate)
  }

  function handleDrop(event) {
    event.preventDefault()
    setDragging(false)
    if (disabled) return
    validateAndSet(event.dataTransfer.files?.[0])
  }

  function handleSelect(event) {
    validateAndSet(event.target.files?.[0])
    event.target.value = ''
  }

  function handleRemove() {
    setError('')
    onClear()
  }

  return (
    <div>
      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,image/jpeg"
        onChange={handleSelect}
        className="hidden"
        disabled={disabled}
      />
      <Alert type="error" message={error} onClose={() => setError('')} className="mb-3" />

      {!file || !previewUrl ? (
        <div
          onDragOver={(event) => {
            event.preventDefault()
            if (!disabled) setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => !disabled && inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(event) => {
            if ((event.key === 'Enter' || event.key === ' ') && !disabled) inputRef.current?.click()
          }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-14 text-center transition ${
            dragging
              ? 'border-brand-500 bg-brand-50/70'
              : 'border-slate-300 bg-slate-50/50 hover:border-brand-400 hover:bg-brand-50/30'
          } ${disabled ? 'pointer-events-none opacity-60' : ''}`}
        >
          <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-white text-brand-600 shadow-card">
            <UploadCloud className="h-7 w-7" />
          </div>
          <p className="mt-4 text-sm font-semibold text-slate-800">
            Drag and drop your dental image here
          </p>
          <p className="mt-1 text-xs text-slate-500">or click to browse from your device</p>
          <span className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-white px-3 py-1.5 text-xs font-medium text-slate-600 shadow-card">
            <ImagePlus className="h-3.5 w-3.5" /> JPG / JPEG · max 10 MB
          </span>
        </div>
      ) : (
        <div className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-900">
          <div className="relative flex h-72 items-center justify-center bg-slate-950 sm:h-96">
            <img src={previewUrl} alt="Selected dental image preview" className="max-h-full max-w-full object-contain" />
            {!disabled && (
              <button
                type="button"
                onClick={handleRemove}
                className="absolute right-3 top-3 rounded-full bg-white/90 p-2 text-slate-700 shadow hover:bg-white"
                aria-label="Remove image"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
          <div className="flex items-center justify-between bg-white px-4 py-3">
            <div className="min-w-0">
              <p className="truncate text-sm font-medium text-slate-800">{file.name}</p>
              <p className="text-xs text-slate-500">{(file.size / (1024 * 1024)).toFixed(2)} MB</p>
            </div>
            {!disabled && (
              <button type="button" onClick={() => inputRef.current?.click()} className="text-xs font-semibold text-brand-700 hover:underline">
                Replace
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
