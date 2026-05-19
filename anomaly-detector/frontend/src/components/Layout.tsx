import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import { useAuthStore } from '@/store/auth';

const NAV_LINK_BASE =
  'block rounded px-3 py-2 text-sm transition-colors';
const NAV_LINK_ACTIVE = 'bg-slate-800 text-slate-100';
const NAV_LINK_IDLE = 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50';

function _classFor({ isActive }: { isActive: boolean }): string {
  return `${NAV_LINK_BASE} ${isActive ? NAV_LINK_ACTIVE : NAV_LINK_IDLE}`;
}

export function Layout(): JSX.Element {
  const username = useAuthStore((state) => state.username);
  const logout = useAuthStore((state) => state.logout);
  const navigate = useNavigate();

  const onLogout = (): void => {
    logout();
    navigate('/dashboard/login', { replace: true });
  };

  return (
    <div className="grid h-full grid-cols-[14rem_1fr] bg-slate-950">
      <aside
        data-testid="sidebar"
        className="flex flex-col border-r border-slate-800 bg-slate-900 p-3"
      >
        <h1 className="mb-4 px-3 text-base font-semibold text-slate-100">Anomaly Detector</h1>
        <nav className="space-y-1">
          <NavLink to="/dashboard" end className={_classFor}>
            Dashboard
          </NavLink>
          <NavLink to="/dashboard/model" className={_classFor}>
            Model
          </NavLink>
        </nav>
        <div className="mt-auto border-t border-slate-800 pt-3">
          {username !== null && (
            <div className="px-3 text-xs text-slate-400">
              signed in as <span className="text-slate-200">{username}</span>
            </div>
          )}
          <button
            type="button"
            data-testid="logout-button"
            onClick={onLogout}
            className="mt-2 w-full rounded px-3 py-1 text-left text-xs text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          >
            Log out
          </button>
        </div>
      </aside>
      <main className="overflow-auto p-6">
        <Outlet />
      </main>
    </div>
  );
}
