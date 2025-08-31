import { Box, Container, Text, Button } from "@chakra-ui/react"
import { createFileRoute } from "@tanstack/react-router"
import { useState } from "react"

import useAuth from "@/hooks/useAuth"
import useCustomToast from "@/hooks/useCustomToast"
import { ReportService, type ReportResponse } from "@/client"
import { useQuery } from "@tanstack/react-query"

export const Route = createFileRoute("/_layout/")({
  component: Dashboard,
})

function Dashboard() {
  const { user: currentUser } = useAuth()
  const [isLoading, setIsLoading] = useState(false)
  const { showSuccessToast, showErrorToast } = useCustomToast()

  const handleGenerateReport = async () => {
    setIsLoading(true)
    try {
      const data: ReportResponse = await ReportService.getReport()
      
      showSuccessToast("Your report has been generated successfully!")
      
      // You can handle the report data here
      console.log("Report markdown:", data.markdown)
      
      // Optionally, you could display the markdown content or save it
      // For now, we'll just log it to the console
      
    } catch (error) {
      console.error("Error generating report:", error)
      showErrorToast("Failed to generate report. Please try again.")
    } finally {
      setIsLoading(false)
    }
  }

  const { data: report } = useQuery<ReportResponse>({
    queryKey: ["report"],
    queryFn: () => ReportService.getReport(),
  })

  return (
    <>
      <Container maxW="full">
        <Box pt={12} m={4}>
          <Text fontSize="2xl" truncate maxW="sm">
            Hi, {currentUser?.full_name || currentUser?.email} 👋🏼
          </Text>
          <Text>Welcome back, nice to see you again!</Text>
          <Button
            onClick={handleGenerateReport}
            loading={isLoading}
            loadingText="Generating..."
            colorScheme="blue"
            mt={4}
          >
            Generate Reports
          </Button>
          <Text>
            {report?.markdown}
          </Text>
        </Box>
      </Container>
    </>
  )
}
