"""ROS check of the safety guard on a private domain (no robot):
ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST python3 src/go2_nav/test/test_safety_guard_ros.py"""
import time, math, rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from go2_nav.safety_guard import SafetyGuard
rclpy.init()
g=SafetyGuard(); t=Node('tester'); out=[]
t.create_subscription(Twist,'cmd_vel_safe',lambda m:out.append(round(m.linear.x,2)),10)
cmd=t.create_publisher(Twist,'cmd_vel',10); scan=t.create_publisher(LaserScan,'scan',qos_profile_sensor_data)
def sc(d):
    s=LaserScan(); s.angle_min=-math.pi; s.angle_increment=math.radians(1); s.range_min=0.1; s.range_max=float('inf'); s.ranges=[d]*360; return s
ex=SingleThreadedExecutor(); ex.add_node(g); ex.add_node(t)
def run(sec, v=None, d=3.0):
    t0=time.time(); out.clear()
    while time.time()-t0<sec:
        scan.publish(sc(d))
        if v is not None: m=Twist(); m.linear.x=v; cmd.publish(m)
        ex.spin_once(timeout_sec=0.05)
    return list(out)
idle=run(1.0); print('idle: %d msgs, all zero=%s'%(len(idle), not any(idle)))
mv=run(1.0, v=0.3); print('driving 0.3 free: max', max(mv))
near=run(0.6, v=0.3, d=0.5); print('obstacle 0.5 m:', near[-3:])
after=run(1.5); z=len(after)-len([x for x in after if x]); print('after stop: %d moving msgs (cmd_timeout), then %d zeros, then quiet'%(len(after)-z, z))
assert len(idle)<=5 and max(mv)>0.25 and near[-1]==0 and z==5 and after[-1]==0
print('guard test ok')
