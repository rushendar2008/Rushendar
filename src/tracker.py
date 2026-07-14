from shapely.geometry import Point, Polygon, LineString

class ZoneTracker:
    def __init__(self, config):
        self.intrusion_polygon = Polygon(config['zones'].get('intrusion_polygon', []))
        self.counting_line = config['zones'].get('counting_line', [0, 0, 0, 0])
        self.line = LineString([(self.counting_line[0], self.counting_line[1]), 
                                (self.counting_line[2], self.counting_line[3])])
        
        # Track previous positions of objects to determine line crossing
        # Dictionary format: {track_id: previous_centroid_point}
        self.previous_positions = {}
        
        self.count_in = 0
        self.count_out = 0

    def check_intrusion(self, centroid):
        """Checks if a point is inside the intrusion polygon."""
        if not self.intrusion_polygon.is_empty:
            point = Point(centroid)
            return self.intrusion_polygon.contains(point)
        return False

    def update_counts(self, track_id, current_centroid):
        """
        Updates count if the object crossed the counting line.
        Returns a string indicating direction if crossed ("in", "out"), else None.
        """
        if self.line.is_empty or self.line.length == 0:
            return None
            
        direction = None
        current_point = Point(current_centroid)

        if track_id in self.previous_positions:
            prev_point = self.previous_positions[track_id]
            movement_line = LineString([prev_point, current_point])
            
            # Check if the movement line intersects with the counting line
            if movement_line.intersects(self.line):
                # Simple logic to determine direction based on y-coordinate (or x-coordinate)
                # This assumes a roughly horizontal or vertical line
                # For horizontal line (y roughly constant):
                if current_point.y > prev_point.y:
                    self.count_in += 1
                    direction = "in"
                else:
                    self.count_out += 1
                    direction = "out"
                    
        self.previous_positions[track_id] = current_point
        
        # Keep dictionary small by removing old IDs (can be handled by main loop periodically)
        return direction
        
    def cleanup_old_tracks(self, active_track_ids):
        """Removes tracked IDs that are no longer active to prevent memory leaks."""
        keys_to_remove = [tid for tid in self.previous_positions.keys() if tid not in active_track_ids]
        for tid in keys_to_remove:
            del self.previous_positions[tid]
