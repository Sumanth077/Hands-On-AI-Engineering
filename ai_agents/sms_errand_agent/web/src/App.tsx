import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { BookingPortalPage } from "./pages/BookingPortalPage";
import { DashboardPage } from "./pages/DashboardPage";
import { SmsSimulatorPage } from "./pages/SmsSimulatorPage";

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<DashboardPage />} />
        <Route path="/book" element={<BookingPortalPage />} />
        <Route path="/sms" element={<SmsSimulatorPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
