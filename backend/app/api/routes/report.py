from app.services.report_service import ReportService
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/report", tags=["report"])


class ReportResponse(BaseModel):
    markdown: str


@router.get("/", response_model=ReportResponse)
async def get_report():
    report_service = ReportService()
    report = await report_service.generate_report()
    # print("report", report)
    # response = report.render()
    
    # Convert blocks to markdown
    markdown_content = ""
    for block in report.blocks:
        if hasattr(block, 'text'):
            # TextBlock
            markdown_content += block.text + "\n\n"
        elif hasattr(block, 'file_path'):
            # ImageBlock
            markdown_content += f"![Image]({block.file_path})\n\n"
    
    return ReportResponse(markdown=markdown_content.strip())
