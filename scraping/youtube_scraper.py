"""
YouTube Scraper
Searches YouTube for top relevant videos demonstrating a given exercise.
"""

from youtube_search import YoutubeSearch

def search_youtube_videos(exercise_name: str, limit: int = 2):
    """
    Search YouTube for exercise tutorial videos.
    
    Args:
        exercise_name (str): Name of the exercise to search for
        limit (int): Maximum number of videos to return
    
    Returns:
        list: List of dictionaries with 'title' and 'link' keys
    """
    try:
        query = f"{exercise_name} exercise tutorial"
        results = YoutubeSearch(query, max_results=limit).to_dict()
        
        videos = []
        for video in results:
            videos.append({
                "title": video.get("title", "Untitled"),
                "link": f"https://www.youtube.com{video.get('url_suffix', '')}",
                "duration": video.get("duration", "")
            })
        return videos
    except Exception as e:
        print(f"❌ YouTube search error for '{exercise_name}': {str(e)}")
        return [{"title": "Error fetching videos", "link": f"Search manually: {query}"}]
