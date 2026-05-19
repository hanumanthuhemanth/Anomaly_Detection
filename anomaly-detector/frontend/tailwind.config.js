/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        severity: {
          high: '#dc2626',
          medium: '#f59e0b',
          low: '#3b82f6',
        },
      },
    },
  },
  plugins: [],
};
