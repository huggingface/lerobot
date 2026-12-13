const {chromium}=require('playwright');
(async()=>{const tmp=require('fs').mkdtempSync(require('path').join(require('os').tmpdir(),'web-twin-'));const b=await chromium.launch({args:['--no-sandbox','--enable-unsafe-swiftshader']});try{const p=await b.newPage({offline:true,viewport:{width:1280,height:800}});p.on('pageerror',e=>console.log(e.message.slice(0,500)));p.on('console',msg=>console.log(msg.text().slice(0,250)));await p.goto(require('url').pathToFileURL(process.cwd()+'/DualArmLab.html').href);await p.waitForTimeout(2200);console.log(await p.locator('body').innerText());await p.screenshot({path:tmp+'/dal.png'});if(process.argv[2]){await p.click('#record');await p.locator('#axes input').first().fill('25');await p.waitForTimeout(900);await p.click('#record');let dl=p.waitForEvent('download');await p.click('#export');await (await dl).saveAs(tmp+'/dal.csv');await p.setInputFiles('#file',tmp+'/dal.csv');await p.click('#play');await p.waitForTimeout(400);console.log(await p.locator('#title').innerText(),await p.locator('#clock').innerText());await p.selectOption('#view',{index:2});await p.waitForTimeout(400);await p.screenshot({path:tmp+'/wrist.png'})}}finally{await b.close()}})()
## 从源码构建

在本目录使用 Python 3、Node.js 24 和 Git 执行以下命令。已有模型仓库时可设置环境变量 `SO_ARM100` 指向仓库根目录，跳过前两行。

```bash
git clone --filter=blob:none --no-checkout https://github.com/TheRobotStudio/SO-ARM100.git
git -C SO-ARM100 checkout 141aea7bcac2744d92998e30268c413202a56f96 -- Simulation/SO101
npm ci
npm run build
npx playwright install chromium
npm test
```

`demo.json` 保存网页使用的两臂标定参数和示例轨迹。build.py 从 TheRobotStudio/SO-ARM100 的 URDF 生成双臂 MJCF，忽略虚拟参考坐标系的惯性。页面内嵌 SO-ARM100 模型网格与 MuJoCo WASM（Apache-2.0，见仓库根目录 LICENSE），以及 Three.js（见 THREE-LICENSE.txt）。测试使用 Chromium 离线打开页面，执行录制、导出、导入、回放和腕摄视角切换。
