import { useEffect, useState } from 'react'
import { ScanLine } from 'lucide-react'
import Alert from '../components/common/Alert'
import ImageDropzone from '../components/analysis/ImageDropzone'
import LoadingSpinner from '../components/common/LoadingSpinner'
import PredictionResults from '../components/analysis/PredictionResults'
import { getErrorMessage } from '../services/api'
import { analyzeImage } from '../services/predictions'

export default function ImageAnalysis() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  function handleFileChange(selected) {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setFile(selected)
    setPreviewUrl(URL.createObjectURL(selected))
    setResult(null)
    setError('')
  }

  function handleClear() {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setFile(null)
    setPreviewUrl(null)
    setResult(null)
    setError('')
  }

  async function handleAnalyze() {
    if (!file) return
    setError('')
    setLoading(true)
    try {
      const data = await analyzeImage(file)
      setResult(data)
    } catch (err) {
      setError(getErrorMessage(err, 'Analysis failed. Please try another JPG image.'))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="card p-6">
        <div className="mb-5">
          <h2 className="text-base font-bold text-slate-900">Upload Dental Image</h2>
          <p className="text-xs text-slate-500">JPG/JPEG radiographs only · processed securely</p>
        </div>

        <ImageDropzone
          file={file}
          previewUrl={previewUrl}
          onChange={handleFileChange}
          onClear={handleClear}
          disabled={loading}
        />

        <div className="mt-5 flex items-center justify-between gap-3">
          <p className="text-xs text-slate-500">
            {file ? 'Ready to analyze' : 'Select an image to begin'}
          </p>
          <button
            type="button"
            onClick={handleAnalyze}
            disabled={!file || loading}
            className="btn-primary min-w-[160px]"
          >
            <ScanLine className="h-4 w-4" />
            {loading ? 'Analyzing...' : 'Analyze Image'}
          </button>
        </div>
      </div>

      <div>
        {loading ? (
          <div className="card flex min-h-[420px] items-center justify-center p-6">
            <LoadingSpinner label="Running CNN inference..." />
          </div>
        ) : result ? (
          <PredictionResults result={result} />
        ) : (
          <div className="card flex min-h-[420px] flex-col items-center justify-center p-8 text-center">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-brand-50 text-brand-600">
              <ScanLine className="h-7 w-7" />
            </div>
            <h3 className="mt-4 text-base font-semibold text-slate-800">Prediction results will appear here</h3>
            <p className="mt-1.5 max-w-xs text-sm text-slate-500">
              Upload a dental image and click Analyze Image to see class confidence scores and detected conditions.
            </p>
            <Alert type="info" className="mt-6 max-w-sm text-left" message="AI-assisted screening only. Always consult a qualified dental professional for diagnosis." />
          </div>
        )}
      </div>
    </div>
  )
}
