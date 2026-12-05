import React from 'react';
import ReactDOM from 'react-dom/client';
import { ThemeProvider, createTheme } from '@mui/material/styles';
import CssBaseline from '@mui/material/CssBaseline';
import App from './App';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import './index.css';

const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 5 * 60 * 1000, refetchOnWindowFocus: false, retry: 1 } },
});

// Bảng màu NutriBudget: lá xanh (dinh dưỡng), ớt đỏ (chi phí), nghệ vàng (nhấn), xanh ngọc (AI/Chatbot)
const theme = createTheme({
  palette: {
    mode: 'light',
    primary: { main: '#2F6B4F', dark: '#1F4D3A', light: '#458A69', contrastText: '#fff' },
    secondary: { main: '#D6452D', dark: '#B03420', contrastText: '#fff' },
    warning: { main: '#E8A317' },
    info: { main: '#0D9488', dark: '#0F766E', light: '#2DD4BF', contrastText: '#fff' },
    background: { default: '#E6EFE6', paper: '#FFFFFF' },
    text: { primary: '#15271E', secondary: '#4A5D52' },
    divider: 'rgba(21, 39, 30, 0.12)',
  },
  typography: {
    fontFamily: "'Be Vietnam Pro', sans-serif",
    h1: { fontWeight: 800, fontSize: '3rem', lineHeight: 1.1, letterSpacing: '-0.02em', '@media (max-width:600px)': { fontSize: '2.1rem' } },
    h2: { fontWeight: 800, fontSize: '2rem', letterSpacing: '-0.015em' },
    h4: { fontWeight: 700, letterSpacing: '-0.01em' },
    h6: { fontWeight: 700 },
    button: { textTransform: 'none', fontWeight: 700 },
  },
  shape: { borderRadius: 12 },
  components: {
    MuiButton: {
      styleOverrides: {
        root: {
          minHeight: 44,
          padding: '10px 24px',
          borderRadius: 10,
          boxShadow: 'none',
          transition: 'all 0.18s ease',
          '&:hover': {
            boxShadow: '0 6px 16px rgba(21, 39, 30, 0.12)',
            transform: 'translateY(-1px)',
          },
        },
      },
    },
    MuiPaper: {
      styleOverrides: {
        root: {
          backgroundImage: 'none',
          border: '1px solid rgba(21, 39, 30, 0.08)',
          boxShadow: '0 6px 20px rgba(21, 39, 30, 0.05)',
        },
      },
    },
  },
});

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <ThemeProvider theme={theme}>
        <CssBaseline />
        <App />
      </ThemeProvider>
    </QueryClientProvider>
  </React.StrictMode>
);