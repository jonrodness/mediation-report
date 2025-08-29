from app.services.report_service import ReportService
from fastapi import APIRouter

router = APIRouter(prefix="/report", tags=["report"])


@router.get("/")
async def get_report():
    report_service = ReportService()
    report = await report_service.generate_report()
    report.render()
