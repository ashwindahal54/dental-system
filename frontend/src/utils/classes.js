export const CLASS_NAMES = [
  'Caries',
  'Fractured_Teeth',
  'Healthy_Teeth',
  'Impacted_Teeth',
  'Infection',
]

export const CLASS_LABELS = {
  Caries: 'Caries',
  Fractured_Teeth: 'Fractured Teeth',
  Healthy_Teeth: 'Healthy Teeth',
  Impacted_Teeth: 'Impacted Teeth',
  Infection: 'Infection',
}

export const CLASS_COLORS = {
  Caries: '#0d9488',
  Fractured_Teeth: '#f59e0b',
  Healthy_Teeth: '#10b981',
  Impacted_Teeth: '#6366f1',
  Infection: '#ef4444',
}

export function labelFor(className) {
  return CLASS_LABELS[className] || className.replace(/_/g, ' ')
}

export function colorFor(className) {
  return CLASS_COLORS[className] || '#64748b'
}
