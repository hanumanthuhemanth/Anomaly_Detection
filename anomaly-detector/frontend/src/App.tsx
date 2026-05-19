import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from '@/components/Layout';
import { RequireAuth } from '@/components/RequireAuth';
import { AlertDetail } from '@/pages/AlertDetail';
import { Dashboard } from '@/pages/Dashboard';
import { Login } from '@/pages/Login';
import { ModelInfo } from '@/pages/ModelInfo';

export function App(): JSX.Element {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/dashboard/login" element={<Login />} />
        <Route element={<RequireAuth />}>
          <Route element={<Layout />}>
            <Route path="/dashboard" element={<Dashboard />} />
            <Route path="/dashboard/alerts/:alertId" element={<AlertDetail />} />
            <Route path="/dashboard/model" element={<ModelInfo />} />
          </Route>
        </Route>
        <Route path="*" element={<Navigate to="/dashboard" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
