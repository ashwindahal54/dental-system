# React Frontend

Modern, responsive light-theme UI for DentalVision AI, built with Vite, React, Tailwind CSS, React Router, Axios, Lucide React, and Recharts.

## Setup

```bash
cp .env.example .env
npm install
npm run dev
```

- Dev server: `http://localhost:5173`
- `/api` requests are proxied to `VITE_BACKEND_URL` (default `http://localhost:8000`).
- `VITE_API_BASE_URL` defaults to `/api`; set it only when serving the API from another origin.
- Production build: `npm run build` (output in `dist/`).

## Pages

- `/login`, `/register`: authentication with client-side validation and error handling.
- `/dashboard`: KPI cards, condition distribution chart, recent predictions, quick analysis CTA.
- `/analyze`: drag-and-drop/browsing, JPG validation, preview, inference indicator, per-class confidence bars and detected conditions.
- `/history`: prediction list, details modal with image and confidence breakdown, deletion.
- `/profile`: account details and sign out.

JWT tokens are stored in `localStorage` under `dental_token` and attached to every API request by `src/services/api.js`. A `401` response clears the session and redirects to `/login` via `AuthContext`.
